#pragma once
#include <cstdint>
namespace basalt::kernels {
// Basalt private types, confined to the named mxfp6 section. Per row K*6 bits then K/32 UE8M0 bytes.
// 1008/1009 are device-only tiled versions of 1006/1007. Never write these to disk.
inline constexpr bool mx6(int t) { return t >= 1006 && t <= 1009; }
void mx6_retile(void *w, int K, int N);
void mx6_decode(int t, const void *weights, const void *q8, float *out, int K, int N, int T, void *stream);
// Same scratch capacity as Q8_1. Each block contains one UE8M0 byte in a 32-bit slot and 32 E4M3 codes.
void mx6_pack(const float *x, void *act, int K, int T, void *stream);
void mx6_mm(int t, const void *w, const void *act, float *out, int K, int N, int T, void *stream,
            const int32_t *ids = nullptr, const void *gate = nullptr, float *z = nullptr, int nz = 0);
// Prompt input is packed once, K32-major. The two matrices have independent BF16 destinations.
void mx6_prefill_pair(int t, const void *w, const void *gate, const uint16_t *x, uint16_t *y, uint16_t *z,
                      int K, int N, int nz, int T, void *scratch, int64_t bytes, void *stream);
void mx6_prefill_packed(int t, const void *w, const void *act, uint16_t *y, int K, int N, int T, void *stream);
} // namespace basalt::kernels
