#ifndef OZGRAFT_SIMD_H
#define OZGRAFT_SIMD_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Power-of-2 K3 4-Trit / Bit-Sliced block layouts:
// 128 weights per block.
// Each trit plane is 32 bytes (128 trits * 2 bits/trit: 00=0, 01=+1, 10=-1).
// K=2: 2 * 32 B + 4 B float32 scale = 68 B / 128 weights.
// K=3: 3 * 32 B + 4 B float32 scale = 100 B / 128 weights.

typedef struct {
    float scale;
    uint8_t planes[2][32];
} oz_k2_block128_t; // 68 bytes

typedef struct {
    float scale;
    uint8_t planes[3][32];
} oz_k3_block128_t; // 100 bytes

// Integer H128 Walsh-Hadamard Transform (0 floats, H128(H128(x)) = 128 * x)
void oz_h128_i32_scalar(const int32_t *in, int32_t *out);
void oz_h128_i32_avx2(const int32_t *in, int32_t *out);

// Reference scalar dot product for K2/K3 bit-sliced blocks against int8_t activations
// Returns int64_t weighted sum (before float scale) or float scaled dot product.
float oz_k3_dot_scalar(const oz_k3_block128_t *blocks, const int8_t *x, size_t n_blocks, int k_planes);

// AVX2 VPSIGNB (_mm256_sign_epi8, 32 trits/cycle, zero multipliers)
float oz_k3_dot_vpsignb_avx2(const oz_k3_block128_t *blocks, const int8_t *x, size_t n_blocks, int k_planes);

// AVX2 T-MAC VPSHUFB (_mm256_shuffle_epi8, 4-trit / 2-nibble LUT)
float oz_k3_dot_tmac_avx2(const oz_k3_block128_t *blocks, const int8_t *x, size_t n_blocks, int k_planes);

// IQ4_XS-style 4-bit quantized dot product baseline (128 weights/block: 4B scale + 64B nibbles = 68B)
typedef struct {
    float scale;
    uint8_t qs[64];
} oz_iq4_block128_t;

float oz_iq4_dot_avx2(const oz_iq4_block128_t *blocks, const int8_t *x, size_t n_blocks);

// Benchmark helper: returns elapsed seconds for `iters` repetitions
double oz_bench_kernel(int kernel_id, const void *blocks, const int8_t *x, size_t n_blocks, int k_planes, int iters, float *out_acc);

#ifdef __cplusplus
}
#endif

#endif // OZGRAFT_SIMD_H
