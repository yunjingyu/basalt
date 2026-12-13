#include <cuda.h>
#include <cstring>
#include "mx_activation.cuh"
#include "basalt/kernels/mxfp6.hpp"
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "basalt/kernels/pdl.hpp"
#include <stdexcept>
#include <algorithm>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {
using mx_activation::Act;
using mx_activation::fp8;
using mx_activation::scale;
template <class F> __global__ void pack(const F *x, Act *a, int rows, int blocks) {
    if constexpr (sizeof(F) == 4) {
        // The next GDN can start its constant weight transfers while this
        // producer packs X. Its pdl_wait guards all reads of X.
        pdl_wait();
        pdl_launch_dependents();
    }
    // In the prompt grid, X selects the token and Y selects eight K128
    // fragments. The decode grid still walks the flat matrix.
    const int tok = blockIdx.x;
    const int k = blockIdx.y * 32 + threadIdx.x / 8;
    int i;
    if constexpr (sizeof(F)==2) {
        if (k >= blocks) return;
        i = (tok*blocks+k)*8 + (threadIdx.x&7);
    } else {
        i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i/8 >= rows*blocks) return;
    }
    const int l = threadIdx.x&7;
    float2 u, v;
    if constexpr (sizeof(F) == 2) {
        const auto *h = (const __half2 *)(x + 4 * i);
        u = __half22float2(h[0]);
        v = __half22float2(h[1]);
    } else {
        float4 f = ((const float4 *)x)[i];
        u = make_float2(f.x, f.y);
        v = make_float2(f.z, f.w);
    }
    float peak = fmaxf(fmaxf(fabsf(u.x), fabsf(u.y)), fmaxf(fabsf(v.x), fabsf(v.y)));
    for (int j = 4; j; j >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(__activemask(), peak, j, 8));
    unsigned d;
    if constexpr (sizeof(F) == 2)
        d = mx_activation::prompt_scale(__float_as_uint(fmaxf(peak, 0.0f)));
    else
        d = scale(peak);
    float r = __uint_as_float((254 - d) << 23);
    const unsigned q = fp8(u.x * r, u.y * r, v.x * r, v.y * r);
    if constexpr (sizeof(F) == 2) {
        const int h = k / 4;
        *mx_activation::prompt_word(a, rows, h, tok, l, k % 4) = q;
        if (!l)
            reinterpret_cast<uint8_t*>(mx_activation::prompt_scales(a, blocks / 4, rows, h, tok))[k % 4] = d;
    } else {
        const int b = i / 8;
        if (!l) a[b].d = d;
        a[b].val[l] = q;
    }
}
inline void pack_prompt(const __half *x, Act *act, int rows, int K, cudaStream_t stream) {
    pack<<<dim3(rows, (K+1023)/1024), 256, 0, stream>>>(x, act, rows, K/32);
}
template <bool E2, int Byte = 0, int LaneB = 0>
__device__ __forceinline__ void dot(float *c, unsigned *a, unsigned b0, unsigned b1, unsigned sa, unsigned sb) {
#define MX6_MMA(F)                                                                                                     \
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32." F                   \
                 ".e4m3.f32.ue8m0 "                                                                                    \
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%12,0},{%11},{%12,%13};"                          \
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])                                                      \
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb), "n"(Byte), "n"(LaneB))
    if constexpr (E2) {
        MX6_MMA("e2m3");
    } else {
        MX6_MMA("e3m2");
    }
#undef MX6_MMA
}
// A stage covers 128 K values. Eight adjacent lanes cover one 96-byte row.
// Shared-memory skew keeps each LDSM group on distinct banks.
__device__ __forceinline__ int slot(int row, int sub) { return row * 8 + (sub ^ (row & 7)); }
// MTP reserves -1 for unfilled context slots. Read row zero for both codes and scales
// without changing the map: the shared MTP mask sets those logits to -inf before sampling.
__device__ __forceinline__ int mx_weight_row(const int32_t *ids, int row) {
    return ids ? max(0, ids[row]) : row;
}
template <int Rows>
__device__ __forceinline__ void fetch(uint4 *dst, const uint8_t *w, int stride, int offset, int row0, int N,
                                      const int32_t *ids) {
    const int tid = threadIdx.x;
#pragma unroll
    for (int r = tid / 8; r < Rows; r += 16) {
        int row = mx_weight_row(ids, min(row0 + r, N - 1));
        int sub = tid % 8;
        const uint8_t *src = w + size_t(row) * stride + offset + sub * 12;
        unsigned a = (unsigned)__cvta_generic_to_shared(dst + slot(r, sub));
#pragma unroll
        for (int j = 0; j < 3; j++)
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(a + 4 * j), "l"(src + 4 * j) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
#include "mxfp6_bulk.cuh"
#include "mxfp6_prompt.cuh"
#include "mxfp6_head.cuh"
template <bool E2, bool Decode, bool FromQ8 = false, bool Tiles = false>
__global__ void tiled(const uint8_t *w, const Act *x, void *y, int K, int N, int T, const int32_t *ids,
                      const uint8_t *gate, void *z, int nz) {
    constexpr int Rows = Decode ? 16 : 64, M = Decode ? 1 : 2, B = Decode ? 1 : 4;
    __shared__ uint4 stage[2][Rows * 8];
    int row0 = blockIdx.x * Rows;
    auto load = [&](int h) {
        if constexpr (Tiles) {
            // Generic Q8 callers and 64-row tails share the compact GDN layout.
            for (int i = threadIdx.x; i < Rows * 8; i += 128) {
                int group = row0/16+i/128;
                const auto *src = w + (group/4*6400+group%4*1536)*(K/128) + h*1536 + i%128*12;
                unsigned dst = mx_shared(stage[h&1]+i);
                for (int j=0;j<3;j++)
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst+4*j), "l"(src+4*j) : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        } else fetch<Rows>(stage[h & 1], w, K / 32 * 25, 96 * h, row0, N, ids);
    };
    __shared__ float partial[Decode ? 4 : 1][32][4];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, g = lane / 4, l = lane % 4;
    if (row0 >= N) {
        row0 -= N;
        w = gate;
        y = z;
        N = nz;
    }
    const int base = Decode ? 0 : (warp / 2) * 32;
    int t0 = Decode ? blockIdx.y * 8 : blockIdx.y * 64 + (warp % 2) * 32;
    int nb = K / 32, stride = nb * 25;
    float acc[M][B][4] = {};
    int sr[M];
#pragma unroll
    for (int m = 0; m < M; m++) {
        int r = min(row0 + base + 16 * m + g + 8 * (lane & 1), N - 1);
        sr[m] = mx_weight_row(ids, r);
    }
    load(0);
    for (int h = 0; h < K / 128; h++) {
        if (h + 1 < K / 128)
            load(h + 1);
        unsigned scales[M];
#pragma unroll
        for (int m = 0; m < M; m++)
            if constexpr (Tiles) {
                int group = row0/16+base/16+m;
                scales[m] = mx_scale_word(w,K/128,group,h,g+8*(lane&1));
            } else scales[m] = *(const unsigned *)(w + size_t(sr[m]) * stride + 24 * nb + 4 * h);
        if (h + 1 < K / 128)
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        else
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
#pragma unroll
        for (int u = 0; u < (Decode ? 1 : 4); u++) {
            int part = Decode ? warp : u, k = h * 4 + part;
            unsigned b[B][2], sb[B];
#pragma unroll
            for (int j = 0; j < B; j++) {
                int tok = min(t0 + j * 8 + g, T - 1);
                // Non-tiled weights and short row tails use the same prompt operands.
                if constexpr (!Decode) {
                    auto v = reinterpret_cast<const uint4*>(x);
                    int H = K/128, idx = ((2*h+part/2)*T+tok)*4+l;
                    b[j][0] = reinterpret_cast<const unsigned*>(v+idx)[2*(part%2)];
                    b[j][1] = reinterpret_cast<const unsigned*>(v+idx)[2*(part%2)+1];
                    sb[j] = (reinterpret_cast<const unsigned*>(v+H*T*8)[h*T+tok]>>(8*part))&255;
                    continue;
                }
                const Act &a = x[tok * nb + k];
                if constexpr (FromQ8) {
                    float d = __half2float(__ushort_as_half(a.d & 65535));
                    sb[j] = scale(d * 127.f);
                    float mul = d * __uint_as_float((254 - sb[j]) << 23);
#pragma unroll
                    for (int v = 0; v < 2; v++) {
                        char4 c = ((const char4 *)a.val)[l + v * 4];
                        b[j][v] = fp8(c.x * mul, c.y * mul, c.z * mul, c.w * mul);
                    }
                } else {
                    sb[j] = a.d;
                    b[j][0] = a.val[l];
                    b[j][1] = a.val[l + 4];
                }
            }
#pragma unroll
            for (int m = 0; m < M; m++) {
                unsigned a[4];
                if constexpr (Tiles) {
                    mx_operand(a, stage[h&1]+(base/16+m)*128+32*part+lane);
                } else {
                auto *src = stage[h & 1] + slot(base + 16 * m + lane % 16, 2 * part + lane / 16);
                asm volatile("ldmatrix.sync.aligned.m8n16.x4.shared.b8x16.b6x16_p32 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                             : "r"((unsigned)__cvta_generic_to_shared(src))
                             : "memory");
                }
#pragma unroll
                for (int j = 0; j < B; j++)
                    dot<E2>(acc[m][j], a, b[j][0], b[j][1], (scales[m] >> (8 * part)) & 255, sb[j]);
            }
        }
        __syncthreads();
    }
    if constexpr (Decode) {
        for (int i = 0; i < 4; i++)
            partial[warp][lane][i] = acc[0][0][i];
        __syncthreads();
        if (warp)
            return;
        for (int r = 1; r < 4; r++)
            for (int i = 0; i < 4; i++)
                acc[0][0][i] += partial[r][lane][i];
    }
#pragma unroll
    for (int m = 0; m < M; m++)
        for (int j = 0; j < B; j++)
            for (int i = 0; i < 4; i++) {
                int tok = t0 + j * 8 + l * 2 + i % 2, row = row0 + base + 16 * m + g + 8 * (i / 2);
                if (tok < T && row < N) {
                    size_t pos = size_t(tok) * N + row;
                    if constexpr (Decode)
                        ((float *)y)[pos] = acc[m][j][i];
                    else
                        ((__nv_bfloat16 *)y)[pos] = __float2bfloat16(acc[m][j][i]);
                }
            }
}
template <bool D, bool Q = false>
void launch(int t, const void *w, const void *x, void *y, int K, int N, int T, cudaStream_t stream,
            const int32_t *ids = nullptr, const void *gate = nullptr, void *z = nullptr, int nz = 0) {
    if (!mx6(t) || K <= 0 || K % 128 || N <= 0 || T <= 0 || (nz && (!gate || !z || N % (D ? 16 : 64) || ids)))
        throw std::invalid_argument("MXFP6 dimensions");
    dim3 grid(D ? (N + nz + 15) / 16 : (N + nz + 63) / 64, D ? (T + 7) / 8 : (T + 63) / 64);
    if (t >= 1008 && (ids || N % 64 || nz % 64 || (K != 2048 && K != 4096)))
        throw std::invalid_argument("MXFP6 tiled layout mismatch");
    if constexpr (D && !Q) {
        if (K == 2048 && !nz && t < 1008) {
            auto head = t == 1006 ? mx_rows<true> : mx_rows<false>;
            head<<<grid,128,0,stream>>>((const uint8_t*)w,(const Act*)x,(float*)y,N,T,ids);
            mx_check(cudaGetLastError());
            return;
        }
    }
    if constexpr (!D) {
        if (t >= 1008 && !(N % 128) && !(nz % 128)) {
            if (K == 2048) return run_prompt_mma<2048>(t,w,x,y,N,T,stream,gate,z,nz);
            return run_prompt_mma<4096>(t,w,x,y,N,T,stream,gate,z,nz);
        }
    }
    if constexpr (D && !Q) if (t >= 1008) {
        if (t == 1008) bulk_launch<true>(w,x,y,K,N,T,stream,gate,static_cast<float*>(z),nz);
        else bulk_launch<false>(w,x,y,K,N,T,stream,gate,static_cast<float*>(z),nz);
        return;
    }
    auto fn = t == 1008 ? tiled<true,D,Q,true> : t == 1009 ? tiled<false,D,Q,true> : t == 1006 ? tiled<true, D, Q> : tiled<false, D, Q>;
    fn<<<grid, 128, 0, stream>>>((const uint8_t *)w, (const Act *)x, y, K, N, T, ids, (const uint8_t *)gate, z, nz);
    if (auto e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
} // namespace
void mx6_retile(void *w, int K, int N) {
    if ((K != 2048 && K != 4096) || N <= 0 || N % 64) throw std::invalid_argument("MXFP6 retile shape");
    int bytes = (1600+256) * (K/128);
    mx_check(cudaFuncSetAttribute(retile, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    retile<<<N/64,256,bytes>>>((unsigned*)w,K);
    mx_check(cudaGetLastError());
    mx_check(cudaStreamSynchronize(nullptr));
}
void mx6_pack(const float *x, void *act, int K, int T, void *stream) {
    launch_pdl(pack<float>, dim3((T * K / 4 + 255) / 256), dim3(256), 0, (cudaStream_t)stream,
               x, (Act *)act, T, K / 32);
    mx_check(cudaGetLastError());
}
void mx6_mm(int t, const void *w, const void *x, float *y, int K, int N, int T, void *stream, const int32_t *ids,
            const void *gate, float *z, int nz) {
    static thread_local bool pair = false, mapped = false;
    if (nz && !pair) {
        basalt::log::info("basalt", "MXFP6 joined QKV + gate, native E4M3 input");
        pair = true;
    }
    if (ids && !mapped) {
        basalt::log::info("basalt", "MXFP6 draft head mapped to main rows");
        mapped = true;
    }
    launch<true>(t, w, x, y, K, N, T, (cudaStream_t)stream, ids, gate, z, nz);
}
void mx6_decode(int t, const void *w, const void *q, float *y, int K, int N, int T, void *stream) {
    // For generic callers which already own an immutable Q8_1 buffer.
    launch<true, true>(t, w, q, y, K, N, T, (cudaStream_t)stream);
}
void mx6_prefill_pair(int t, const void *w, const void *gate, const uint16_t *x, uint16_t *y, uint16_t *z,
                      int K, int N, int nz, int T, void *buf, int64_t bytes, void *s) {
    auto stream = (cudaStream_t)s;
    if (!buf || !x || !w || !y || !gate || !z || K <= 0 || K % 128 || nz <= 0 || T <= 0 ||
        bytes < int64_t(K / 32) * int64_t(sizeof(Act)))
        throw std::invalid_argument("invalid MXFP6 pair or workspace");
    const int cap = int(std::min<int64_t>(T, bytes / (K / 32 * sizeof(Act))));
    for (int i = 0; i < T; i += cap) {
        const int n = std::min(cap, T - i);
        pack_prompt((const __half *)x + size_t(i)*K, (Act *)buf, n, K, stream);
        launch<false>(t, w, buf, y + size_t(i) * N, K, N, n, stream, nullptr, gate, z + size_t(i) * nz, nz);
    }
}
void mx6_prefill_packed(int t, const void *w, const void *act, uint16_t *y, int K, int N, int T, void *s) {
    launch<false>(t, w, act, y, K, N, T, (cudaStream_t)s);
}
} // namespace basalt::kernels
