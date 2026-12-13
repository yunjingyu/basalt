// Qwen4 K=2048 row-packed MXFP6. Keep the exact four-warp accumulation
// order for both verification and mapped MTP. Fetch all 64 exponents in
// vector loads once, then keep two K128 reads in flight across the MMA.
template <bool E2>
__global__ void mx_rows(const uint8_t *w, const Act *x, float *y, int N, int T,
                        const int *ids) {
  constexpr int Stages = 3;
  __shared__ uint4 stage[Stages][128];
  __shared__ float4 partial[4][32];
  int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane / 4,
      l = lane % 4;
  int row0 = blockIdx.x * 16;
  int sr = mx_weight_row(ids, min(row0 + g + 8 * (lane & 1), N - 1));
  auto sw = (const uint4 *)(w + size_t(sr) * 1600 + 1536);
  uint4 sc[4] = {sw[0], sw[1], sw[2], sw[3]};
  int r = mx_weight_row(ids, min(row0 + tid / 8, N - 1));
  auto src = w + size_t(r) * 1600 + tid % 8 * 12;
  auto fetchrow = [&](int h) {
    unsigned d = (unsigned)__cvta_generic_to_shared(stage[h % Stages] +
                                                    slot(tid / 8, tid % 8));
#pragma unroll
    for (int j = 0; j < 3; j++)
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(d + 4 * j),
                   "l"(src + 96 * h + 4 * j)
                   : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
#pragma unroll
  for (int i = 0; i < Stages - 1; i++)
    fetchrow(i);
  float c[4] = {};
#pragma unroll
  for (int h = 0; h < 16; h++) {
    auto &b = x[min(int(blockIdx.y) * 8 + g, T - 1) * 64 + 4 * h + wp];
    unsigned v0 = b.val[l], v1 = b.val[l + 4], d = b.d;
    if (h + Stages - 2 < 16)
      asm volatile("cp.async.wait_group %0;" ::"n"(Stages - 2) : "memory");
    else
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    // Also fences consumers of the slot that fetchrow is about to reuse.
    __syncthreads();
    if (h + Stages - 1 < 16)
      fetchrow(h + Stages - 1);
    auto p = stage[h % Stages] + slot(lane % 16, wp * 2 + lane / 16);
    unsigned a[4];
    asm volatile("ldmatrix.sync.aligned.m8n16.x4.shared.b8x16.b6x16_p32 "
                 "{%0,%1,%2,%3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"((unsigned)__cvta_generic_to_shared(p))
                 : "memory");
    dot<E2>(c, a, v0, v1, (((unsigned *)sc)[h] >> (8 * wp)) & 255, d);
  }
  partial[wp][lane] = make_float4(c[0], c[1], c[2], c[3]);
  __syncthreads();
  if (wp)
    return;
#pragma unroll
  for (int j = 1; j < 4; j++) {
    float4 v = partial[j][lane];
    c[0] += v.x;
    c[1] += v.y;
    c[2] += v.z;
    c[3] += v.w;
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    int t = blockIdx.y * 8 + l * 2 + i % 2, row = row0 + g + 8 * (i / 2);
    if (t < T && row < N)
      y[t * N + row] = c[i];
  }
}
