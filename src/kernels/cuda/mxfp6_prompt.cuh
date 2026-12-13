__device__ __forceinline__ void mx_prompt_issue(int tokens, const MxMaps *maps, int h, int group, uint4 *dst, unsigned bar) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(6144 + tokens * 64) : "memory");
  asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], "
               "[%1,{0,%2,%3,%4}], [%5];" ::"r"(mx_shared(dst)),
               "l"(&maps->code), "r"(8 * h), "r"(group % 4), "r"(group / 4), "r"(bar)
               : "memory");
}

// Packed activations are [K/64][T][64 bytes] followed by the K128 exponent words.
// A 3-D tile keeps the last token tile within its own K slice (TMA pads the tail).
inline MxMap mx_prompt_map(const void *x, int K, int T, int tokens) {
  const cuuint64_t dim[] = {64, cuuint64_t(T), cuuint64_t(K / 64)};
  const cuuint64_t strides[] = {64, 64ULL * T};
  const cuuint32_t box[] = {64, cuuint32_t(tokens), 1}, step[] = {1, 1, 1};
  CUtensorMap tm{};
  if (mx_encoder()(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<void *>(x), dim, strides, box, step,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    throw std::runtime_error("MXFP6 activation tensor map: invalid base, shape or stride");
  MxMap map;
  std::memcpy(&map, &tm, sizeof tm);
  return map;
}

// Exact division of a non-negative tile index. Precompute the reciprocal
// when launching; rounding down can underestimate the quotient by at most one.
struct MxDiv {
  unsigned divisor, reciprocal;
  explicit MxDiv(unsigned d) : divisor(d), reciprocal(~0u / d) {}
  __device__ int quotient(unsigned index) const {
    unsigned q = __umulhi(index, reciprocal);
    return q + (index - q * divisor >= divisor);
  }
};

// Two K64 stages. Give each consumer a separate 2 KiB transpose area
// so that the producer can reuse both stages during the BF16 stores.
template <int BT> struct PromptTile {
  static_assert(BT == 64 || BT == 32 || BT == 16);
  static constexpr int pairs = BT == 64 ? 2 : 1;
  static constexpr int threads = 32 * (1 + 2 * pairs);
  static constexpr int bytes = 2 * (128 + BT) * 64 + pairs * 4096 + 128;
  static constexpr int resident = BT == 64 ? 3 : 4;
};

template <bool E2, int K, int BT>
__global__ void __launch_bounds__(PromptTile<BT>::threads, PromptTile<BT>::resident)
    prompt_mma(const __grid_constant__ MxMaps main_map, const __grid_constant__ MxMap input,
               const unsigned *__restrict__ exp, __nv_bfloat16 *dst, int N, int T,
               const __grid_constant__ MxMaps gate_map, __nv_bfloat16 *z, int nz, MxDiv stripe, MxDiv group_size,
               int total) {
  constexpr int M = 4, W = PromptTile<BT>::pairs, B = BT / (8 * W), H = K / 128;
  extern __shared__ __align__(128) unsigned char prompt_storage[];
  auto acts = reinterpret_cast<uint4 *>(prompt_storage);
  auto weights = acts + 8 * BT;
  auto full = reinterpret_cast<unsigned long long *>(weights + 1024 + W * 256);
  auto empty = full + 2;
  if (!threadIdx.x) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(mx_shared(full + i)) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(mx_shared(empty + i)), "n"(2 * W) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  // Consecutive CTAs share the same eight row tiles across the prompt.
  auto origin = [&](int tile, int &row, int &tok) {
    int group = K == 2048 ? group_size.quotient(tile) : 0;
    int within = tile - group * group_size.divisor;
    int ty = stripe.quotient(within);
    row = ((group - ty) * stripe.divisor + within) * 128;
    tok = BT == 64 ? ty * 64 : (T - 1) / 64 * 64;
  };
  // One producer warp. Both transfers signal the same barrier. Count the
  // unpadded 6-bit codes plus the FP8 bytes, not the padded shared footprint.
  // The number of stages per tile is a multiple of four so both parity bits repeat at a tile boundary.
  static_assert((2 * H) % 4 == 0);
  if (threadIdx.x < 32) {
    if (!threadIdx.x) {
      for (int tile = blockIdx.x; tile < total; tile += gridDim.x) {
        int row, tok;
        origin(tile, row, tok);
        const auto *map = row < N ? &main_map : &gate_map;
        if (row >= N)
          row -= N;
#pragma unroll 2
        for (int h = 0; h < 2 * H; ++h) {
          int st = h & 1;
          mx_wait(mx_shared(empty + st), 1 ^ ((h >> 1) & 1));
          unsigned bar = mx_shared(full + st);
          mx_prompt_issue(BT, map, h, row / 16, weights + st * 512, bar);
          asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                       "[%0], [%1,{0,%2,%3}], [%4];" ::"r"(mx_shared(acts + st * BT * 4)),
                       "l"(&input), "r"(tok), "r"(h), "r"(bar)
                       : "memory");
        }
      }
    }
    return;
  }
  const int wp = threadIdx.x / 32 - 1, lane = threadIdx.x % 32, g = lane / 4, l = lane % 4, r = wp / W * M;
  auto release = [&](int st) {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (!lane)
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(mx_shared(empty + st)) : "memory");
  };
  for (int tile = blockIdx.x; tile < total; tile += gridDim.x) {
    int row0, t0;
    origin(tile, row0, t0);
    t0 += (wp % W) * 32;
    const auto *map = row0 < N ? &main_map : &gate_map;
    if (row0 >= N)
      row0 -= N;
    const auto *sc = map->base + ((unsigned(row0) / 64 + wp / W) * 400 + 384) * H + g + 8 * (lane & 1);
    float acc[M][B][4] = {};
    // One quad covers up to four token groups. Each lane supplies a packed
    // K128 exponent word; the MMA selects both the lane and the K32 byte.
    int tok = min(t0 + 8 * l + g, T - 1);
#pragma unroll 1
    for (int h = 0; h < H; ++h) {
      const uint4 scales = sc[16u * h];
      const unsigned sb = exp[h * T + tok];
      auto consume = [&]<int half>() {
        auto data = weights + half * 512 + r * 64 + lane;
        mx_wait(mx_shared(full + half), h & 1);
        uint4 b[B];
#pragma unroll
        for (int j = 0; j < B; ++j)
          b[j] = acts[half * BT * 4 + (wp % W) * 128 + j * 32 + lane];
        auto multiply = [&]<int step>() {
          constexpr int u = 2 * half + step;
#pragma unroll
          for (int m = 0; m < M; ++m) {
            unsigned a[4];
            mx_operand(a, data + m * 64 + 32 * step);
            unsigned sa = reinterpret_cast<const unsigned *>(&scales)[m];
            auto column = [&]<int j>() {
              dot<E2, u, j>(acc[m][j], a, step ? b[j].z : b[j].x, step ? b[j].w : b[j].y, sa, sb);
            };
            column.template operator()<0>();
            column.template operator()<1>();
            if constexpr (B == 4) {
              column.template operator()<2>();
              column.template operator()<3>();
            }
          }
        };
        multiply.template operator()<0>();
        multiply.template operator()<1>();
        release(half);
      };
      consume.template operator()<0>();
      consume.template operator()<1>();
    }
    // Both buffers can already be refilled while we store the output.
    // Compute the transpose addresses here, so their registers do not
    // stay live through the MMA loop.
    unsigned store_tid, store_tile;
    asm volatile("mov.u32 %0, %1;" : "=r"(store_tile) : "r"(tile));
    int first, token;
    origin(store_tile, first, token);
    auto out = first < N ? dst : z;
    int width = first < N ? N : nz;
    if (first >= N)
      first -= N;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(store_tid));
    const int store_lane = store_tid & 31;
    uint4 *scratch = weights + 1024 + (store_tid / 32 - 1) * 128;
#pragma unroll
    for (int part = 0; part < B; part += 2) {
      if (part) __syncwarp();
#pragma unroll
      for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
          unsigned lo, hi;
          asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(lo) : "f"(acc[m][part + j][1]), "f"(acc[m][part + j][0]));
          asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(hi) : "f"(acc[m][part + j][3]), "f"(acc[m][part + j][2]));
          int tok = store_lane & 7, vec = 2 * m + ((store_lane >> 3) & 1);
          unsigned address = mx_shared(scratch + j * 64 + tok * 8 + (vec ^ tok));
          asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1,%2};" ::"r"(address), "r"(lo),
                       "r"(hi)
                       : "memory");
        }
      }
      __syncwarp();
#pragma unroll
      for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          int t = store_lane / 8 + 4 * i, vec = store_lane % 8;
          int tok = token + ((store_tid / 32 - 1) % W) * 32 + 8 * (part + j) + t;
          if (tok < T)
            *(uint4 *)(out + size_t(tok) * width + first + ((store_tid / 32 - 1) / W) * 64 + vec * 8) =
                scratch[j * 64 + t * 8 + (vec ^ t)];
        }
      }
    }
    __syncwarp();
  }
}

template <int K>
void run_prompt_mma(int t, const void *w, const void *x, void *y, int N, int T, cudaStream_t stream,
                    const void *gate, void *z, int nz) {
  const int tiles = (N + nz) / 128;
  const int stripe = K == 2048 && nz && tiles % 8 == 0 ? 8 : tiles;
  int device, sms;
  mx_check(cudaGetDevice(&device));
  mx_check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  auto exp = static_cast<const unsigned *>(x) + size_t(K / 4) * T;
  auto main_map = mx_maps(w, K, N, true), gate_map = mx_maps(gate, K, nz, true);
  auto run = [&]<int BT>(int tokens) {
    using Tile = PromptTile<BT>;
    auto fn = t == 1008 ? prompt_mma<true, K, BT> : prompt_mma<false, K, BT>;
    fn<<<std::min(tiles * tokens, Tile::resident * sms), Tile::threads, Tile::bytes, stream>>>(
        main_map, mx_prompt_map(x, K, T, BT), exp, (__nv_bfloat16 *)y, N, T, gate_map,
        (__nv_bfloat16 *)z, nz, MxDiv(stripe), MxDiv(stripe * tokens), tiles * tokens);
    mx_check(cudaGetLastError());
  };
  // The wide projection has enough output rows for a separate short tile.
  // Keep the full token stride for the TMA map and exponent words.
  if constexpr (K == 2048) {
    const int tail = T % 64;
    if (tail && tail <= 32) {
      if (T >= 64) run.template operator()<64>(T / 64);
      if (tail <= 16) run.template operator()<16>(1);
      else run.template operator()<32>(1);
      return;
    }
  }
  run.template operator()<64>((T + 63) / 64);
}
