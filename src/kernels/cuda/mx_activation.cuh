#pragma once
#include <cuda_fp8.h>
namespace basalt::kernels::mx_activation {
// One vector per lane and K64: (lo0, hi0, lo1, hi1). Two K64s
// share a word of four K32 exponents. Decode uses the row-major Act.
__device__ __forceinline__ unsigned* prompt_word(void* data, int T, int h, int tok, int word, int k) {
    int index = (((2*h+k/2)*T+tok)*4+word%4)*4 + 2*(k%2) + word/4;
    return static_cast<unsigned*>(data) + index;
}
__device__ __forceinline__ unsigned* prompt_scales(void* data,int H,int T,int h,int tok) {
    return static_cast<unsigned*>(data) + H*T*32+h*T+tok;
}
struct Act {
    unsigned d, val[8];
};
__device__ __forceinline__ unsigned fp8(float x, float y, float z, float w) {
    return __nv_cvt_float2_to_fp8x2(make_float2(x, y), __NV_SATFINITE, __NV_E4M3) |
           (unsigned(__nv_cvt_float2_to_fp8x2(make_float2(z, w), __NV_SATFINITE, __NV_E4M3)) << 16);
}
__device__ __forceinline__ unsigned scale(float peak) {
    return unsigned(max(1, min(254, 127 + int(ceilf(log2f(fmaxf(peak / 448.f, 0x1p-126f)))))));
}
// Prompt values were rounded to FP16. Every finite nonzero magnitude is
// normal in FP32. Since 448 = 1.75 * 2^8, adjust the biased exponent by -8
// and carry only for a mantissa strictly above 0x600000 (1.75).
__device__ __forceinline__ unsigned prompt_scale(unsigned magnitude) {
    if (magnitude == 0x7f800000u) return 254;
    const int exponent = int((magnitude + 0x1fffffu) >> 23);
    return unsigned(max(1, exponent - 8));
}
} // namespace basalt::kernels::mx_activation
