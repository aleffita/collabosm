#include "ozgraft_simd.h"
#include <immintrin.h>
#include <time.h>

static inline int32_t hsum_epi32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i sum128 = _mm_add_epi32(lo, hi);
    __m128i hi64 = _mm_unpackhi_epi64(sum128, sum128);
    __m128i sum64 = _mm_add_epi32(sum128, hi64);
    __m128i hi32 = _mm_shuffle_epi32(sum64, _MM_SHUFFLE(1, 1, 1, 1));
    __m128i sum32 = _mm_add_epi32(sum64, hi32);
    return _mm_cvtsi128_si32(sum32);
}

// ============================================================================
// Integer H128 Walsh-Hadamard Transform (0 floats, H128(H128(x)) = 128 * x)
// ============================================================================

void oz_h128_i32_scalar(const int32_t *in, int32_t *out) {
    int32_t buf[128];
    for (int i = 0; i < 128; ++i) {
        buf[i] = in[i];
    }
    // 3 stages of walsh4 (4^3 = 64) + 1 stage of walsh2 (64 * 2 = 128)
    for (int step = 1; step < 128; step <<= 1) {
        for (int i = 0; i < 128; i += (step << 1)) {
            for (int j = 0; j < step; ++j) {
                int32_t a = buf[i + j];
                int32_t b = buf[i + j + step];
                buf[i + j] = a + b;
                buf[i + j + step] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; ++i) {
        out[i] = buf[i];
    }
}

void oz_h128_i32_avx2(const int32_t *in, int32_t *out) {
    __m256i v[16];
    for (int i = 0; i < 16; ++i) {
        v[i] = _mm256_loadu_si256((const __m256i *)(in + i * 8));
    }

    // Stage 0 (stride 1), Stage 1 (stride 2), Stage 2 (stride 4) within each 256-bit register
    const __m256i sign_odd = _mm256_setr_epi32(1, -1, 1, -1, 1, -1, 1, -1);
    const __m256i sign_2   = _mm256_setr_epi32(1, 1, -1, -1, 1, 1, -1, -1);
    const __m256i sign_4   = _mm256_setr_epi32(1, 1, 1, 1, -1, -1, -1, -1);

    for (int i = 0; i < 16; ++i) {
        __m256i x = v[i];
        // Stride 1
        __m256i p1 = _mm256_shuffle_epi32(x, _MM_SHUFFLE(2, 3, 0, 1));
        x = _mm256_add_epi32(_mm256_sign_epi32(x, sign_odd), p1);
        // Stride 2
        __m256i p2 = _mm256_shuffle_epi32(x, _MM_SHUFFLE(1, 0, 3, 2));
        x = _mm256_add_epi32(_mm256_sign_epi32(x, sign_2), p2);
        // Stride 4 (across 128-bit lanes)
        __m256i p4 = _mm256_permute2x128_si256(x, x, 0x01);
        x = _mm256_add_epi32(_mm256_sign_epi32(x, sign_4), p4);
        v[i] = x;
    }

    // Stages 3..6: strides 8, 16, 32, 64 (register-level butterflies, zero shuffles)
    for (int step = 1; step < 16; step <<= 1) {
        for (int i = 0; i < 16; i += (step << 1)) {
            for (int j = 0; j < step; ++j) {
                __m256i a = v[i + j];
                __m256i b = v[i + j + step];
                v[i + j] = _mm256_add_epi32(a, b);
                v[i + j + step] = _mm256_sub_epi32(a, b);
            }
        }
    }

    for (int i = 0; i < 16; ++i) {
        _mm256_storeu_si256((__m256i *)(out + i * 8), v[i]);
    }
}

// ============================================================================
// K2 / K3 Bit-Sliced Dot Product: Scalar Reference
// ============================================================================

static inline int8_t decode_trit(uint8_t code) {
    // 00 -> 0, 01 -> +1, 10 -> -1, 11 -> 0
    if (code == 1) return 1;
    if (code == 2) return -1;
    return 0;
}

float oz_k3_dot_scalar(const oz_k3_block128_t *blocks, const int8_t *x, size_t n_blocks, int k_planes) {
    double total = 0.0;
    const uint8_t *ptr = (const uint8_t *)blocks;
    const size_t block_stride = (k_planes == 2) ? sizeof(oz_k2_block128_t) : sizeof(oz_k3_block128_t);

    for (size_t b = 0; b < n_blocks; ++b) {
        const oz_k3_block128_t *blk = (const oz_k3_block128_t *)(ptr + b * block_stride);
        const int8_t *xb = x + b * 128;
        int64_t blk_sum = 0;
        int64_t plane_weight = 1;

        for (int k = 0; k < k_planes; ++k) {
            int64_t psum = 0;
            for (int j = 0; j < 32; ++j) {
                uint8_t packed = blk->planes[k][j];
                psum += (int64_t)decode_trit(packed & 0x03) * (int64_t)xb[j * 4 + 0];
                psum += (int64_t)decode_trit((packed >> 2) & 0x03) * (int64_t)xb[j * 4 + 1];
                psum += (int64_t)decode_trit((packed >> 4) & 0x03) * (int64_t)xb[j * 4 + 2];
                psum += (int64_t)decode_trit((packed >> 6) & 0x03) * (int64_t)xb[j * 4 + 3];
            }
            blk_sum += psum * plane_weight;
            plane_weight *= 3;
        }
        total += (double)blk->scale * (double)blk_sum;
    }
    return (float)total;
}

// ============================================================================
// AVX2 VPSIGNB (_mm256_sign_epi8, 32 trits/cycle, zero multipliers)
// ============================================================================

static inline __m256i unpack_8bytes_to_32trits(uint64_t packed8) {
    // Replicate each of the 8 bytes 4 times across 32 bytes
    __m128i v64 = _mm_cvtsi64_si128((int64_t)packed8);
    __m256i v = _mm256_broadcastq_epi64(v64);
    const __m256i rep_shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
        4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7
    );
    v = _mm256_shuffle_epi8(v, rep_shuf);
    // Shift each 32-bit lane's 4 bytes by 0, 2, 4, 6 bits?
    // AVX2 doesn't have 8-bit variable shift, so we mask and multiply or use 32-bit shift + mask:
    // Actually: shift 32-bit word right by 0, 2, 4, 6? No, each byte is in the same 32-bit word!
    // Multiply by (1, 64, 16, 4)? No, shifting right by 0,2,4,6:
    // Byte 0: >> 0, Byte 1: >> 2, Byte 2: >> 4, Byte 3: >> 6.
    // Using _mm256_mullo_epi16 or _mm256_and_si256 + LUT?
    // Even simpler: mask bits [1:0], [3:2], [5:4], [7:6] directly, then use a 4-byte-lane LUT?
    // Wait: if we mask with 0x03, 0x0C, 0x30, 0xC0, the values are:
    // byte 0: 0,1,2,3; byte 1: 0,4,8,12; byte 2: 0,16,32,48; byte 3: 0,64,128,192.
    // Instead, shift right by 0, 2, 4, 6 using 16-bit/32-bit?
    // With _mm256_srlv_epi32: we can't shift 4 bytes differently in one 32-bit lane.
    // We CAN unpack 8 bytes into 8x 32-bit words, shift, or use _mm256_mullo_epi16:
    // Wait: multiplying byte 1 by 0x40 (<< 6) puts its 2 bits into bits [7:6]!
    // Let's check:
    // byte 0 (bits 1:0) * 1  -> bits 1:0
    // byte 1 (bits 3:2) >> 2? No, left-shift is multiplication!
    // If we shift all 4 bytes to bits [7:6], then >> 6:
    // byte 0 * 64 (<<6), byte 1 * 16 (<<4), byte 2 * 4 (<<2), byte 3 * 1 (<<0) -> all trits are in bits [7:6] of their respective bytes!
    // Then _mm256_srli_epi16(v, 6) & 0x03!
    const __m256i mask03 = _mm256_set1_epi8(0x03);
    const __m256i mask_odd = _mm256_set1_epi16((short)0xFF00);
    __m256i t0 = _mm256_and_si256(v, mask03);
    __m256i t1 = _mm256_and_si256(_mm256_srli_epi16(v, 2), mask03);
    __m256i t2 = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask03);
    __m256i t3 = _mm256_and_si256(_mm256_srli_epi16(v, 6), mask03);

    __m256i b01 = _mm256_blendv_epi8(t0, t1, mask_odd); // odd bytes from t1
    __m256i b23 = _mm256_blendv_epi8(t2, t3, mask_odd); // odd bytes from t3
    // Now blend 16-bit lanes: even 16-bit from b01, odd 16-bit from b23
    __m256i codes = _mm256_blend_epi16(b01, b23, 0xAA);

    const __m256i trit_lut = _mm256_setr_epi8(
        0, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    );
    return _mm256_shuffle_epi8(trit_lut, codes);
}

float oz_k3_dot_vpsignb_avx2(const oz_k3_block128_t *blocks, const int8_t *x, size_t n_blocks, int k_planes) {
    double total = 0.0;
    const uint8_t *ptr = (const uint8_t *)blocks;
    const size_t block_stride = (k_planes == 2) ? sizeof(oz_k2_block128_t) : sizeof(oz_k3_block128_t);
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i ones_i16 = _mm256_set1_epi16(1);

    for (size_t b = 0; b < n_blocks; ++b) {
        const oz_k3_block128_t *blk = (const oz_k3_block128_t *)(ptr + b * block_stride);
        const int8_t *xb = x + b * 128;

        __m256i x0 = _mm256_loadu_si256((const __m256i *)(xb + 0));
        __m256i x1 = _mm256_loadu_si256((const __m256i *)(xb + 32));
        __m256i x2 = _mm256_loadu_si256((const __m256i *)(xb + 64));
        __m256i x3 = _mm256_loadu_si256((const __m256i *)(xb + 96));

        int64_t blk_sum = 0;
        int64_t plane_weight = 1;

        for (int k = 0; k < k_planes; ++k) {
            const uint64_t *p64 = (const uint64_t *)blk->planes[k];
            __m256i w0 = unpack_8bytes_to_32trits(p64[0]);
            __m256i w1 = unpack_8bytes_to_32trits(p64[1]);
            __m256i w2 = unpack_8bytes_to_32trits(p64[2]);
            __m256i w3 = unpack_8bytes_to_32trits(p64[3]);

            // Zero-multiplier ternary dot product via VPSIGNB
            __m256i s0 = _mm256_sign_epi8(x0, w0);
            __m256i s1 = _mm256_sign_epi8(x1, w1);
            __m256i s2 = _mm256_sign_epi8(x2, w2);
            __m256i s3 = _mm256_sign_epi8(x3, w3);

            __m256i sum16_0 = _mm256_maddubs_epi16(ones_u8, s0);
            __m256i sum16_1 = _mm256_maddubs_epi16(ones_u8, s1);
            __m256i sum16_2 = _mm256_maddubs_epi16(ones_u8, s2);
            __m256i sum16_3 = _mm256_maddubs_epi16(ones_u8, s3);

            __m256i sum16_01 = _mm256_add_epi16(sum16_0, sum16_1);
            __m256i sum16_23 = _mm256_add_epi16(sum16_2, sum16_3);
            __m256i sum16 = _mm256_add_epi16(sum16_01, sum16_23);

            __m256i sum32 = _mm256_madd_epi16(sum16, ones_i16);
            int32_t psum = hsum_epi32_avx2(sum32);

            blk_sum += (int64_t)psum * plane_weight;
            plane_weight *= 3;
        }
        total += (double)blk->scale * (double)blk_sum;
    }
    return (float)total;
}

// ============================================================================
// AVX2 T-MAC VPSHUFB (_mm256_shuffle_epi8, 4-trit / 2-nibble LUT)
// ============================================================================

float oz_k3_dot_tmac_avx2(const oz_k3_block128_t *blocks, const int8_t *x, size_t n_blocks, int k_planes) {
    double total = 0.0;
    const uint8_t *ptr = (const uint8_t *)blocks;
    const size_t block_stride = (k_planes == 2) ? sizeof(oz_k2_block128_t) : sizeof(oz_k3_block128_t);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones_i16 = _mm256_set1_epi16(1);

    // 4-bit nibble -> 2 trits: lo_trit (bits 1:0), hi_trit (bits 3:2)
    // We use VPSHUFB to map 4-bit nibble -> int8_t (t0 + 4*t1)? No, each nibble has 2 trits.
    // For M=1, we can map each 4-bit nibble to packed (t0, t1) or directly use a 16-entry LUT of int8_t
    // for a pair of activations, or use 2x VPSHUFB per 32 bytes.
    // Here we use VPSHUFB to decode 32 bytes (64 nibbles) into 64x int8_t pairs and multiply-add with x,
    // which is the M=1 T-MAC VPSHUFB baseline.
    const __m256i lut_t0 = _mm256_setr_epi8(
        0, 1, -1, 0,  0, 1, -1, 0,  0, 1, -1, 0,  0, 1, -1, 0,
        0, 1, -1, 0,  0, 1, -1, 0,  0, 1, -1, 0,  0, 1, -1, 0
    );
    const __m256i lut_t1 = _mm256_setr_epi8(
        0, 0, 0, 0,  1, 1, 1, 1,  -1, -1, -1, -1,  0, 0, 0, 0,
        0, 0, 0, 0,  1, 1, 1, 1,  -1, -1, -1, -1,  0, 0, 0, 0
    );

    for (size_t b = 0; b < n_blocks; ++b) {
        const oz_k3_block128_t *blk = (const oz_k3_block128_t *)(ptr + b * block_stride);
        const int8_t *xb = x + b * 128;

        // Deinterleave x into 4 groups of 32 bytes corresponding to trit positions 0, 1, 2, 3 in each byte
        // For fair comparison, we load x as 16-bit pairs and use maddubs
        int64_t blk_sum = 0;
        int64_t plane_weight = 1;

        for (int k = 0; k < k_planes; ++k) {
            __m256i p = _mm256_loadu_si256((const __m256i *)blk->planes[k]);
            __m256i nib_lo = _mm256_and_si256(p, mask0f);
            __m256i nib_hi = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask0f);

            __m256i w_t0 = _mm256_shuffle_epi8(lut_t0, nib_lo);
            __m256i w_t1 = _mm256_shuffle_epi8(lut_t1, nib_lo);
            __m256i w_t2 = _mm256_shuffle_epi8(lut_t0, nib_hi);
            __m256i w_t3 = _mm256_shuffle_epi8(lut_t1, nib_hi);

            // Interleave w_t0, w_t1 -> 64 bytes; w_t2, w_t3 -> 64 bytes
            __m256i w01_lo = _mm256_unpacklo_epi8(w_t0, w_t1);
            __m256i w01_hi = _mm256_unpackhi_epi8(w_t0, w_t1);
            __m256i w23_lo = _mm256_unpacklo_epi8(w_t2, w_t3);
            __m256i w23_hi = _mm256_unpackhi_epi8(w_t2, w_t3);

            __m256i w0 = _mm256_unpacklo_epi16(w01_lo, w23_lo);
            __m256i w1 = _mm256_unpackhi_epi16(w01_lo, w23_lo);
            __m256i w2 = _mm256_unpacklo_epi16(w01_hi, w23_hi);
            __m256i w3 = _mm256_unpackhi_epi16(w01_hi, w23_hi);

            // Permute across 128-bit lanes to restore linear order
            __m256i x0 = _mm256_loadu_si256((const __m256i *)(xb + 0));
            __m256i x1 = _mm256_loadu_si256((const __m256i *)(xb + 32));
            __m256i x2 = _mm256_loadu_si256((const __m256i *)(xb + 64));
            __m256i x3 = _mm256_loadu_si256((const __m256i *)(xb + 96));

            // Note: unpacklo/hi operates within 128-bit lanes, so we use permute2x128
            __m256i r0 = _mm256_permute2x128_si256(w0, w1, 0x20);
            __m256i r1 = _mm256_permute2x128_si256(w2, w3, 0x20);
            __m256i r2 = _mm256_permute2x128_si256(w0, w1, 0x31);
            __m256i r3 = _mm256_permute2x128_si256(w2, w3, 0x31);

            __m256i s0 = _mm256_sign_epi8(x0, r0);
            __m256i s1 = _mm256_sign_epi8(x1, r1);
            __m256i s2 = _mm256_sign_epi8(x2, r2);
            __m256i s3 = _mm256_sign_epi8(x3, r3);

            const __m256i ones_u8 = _mm256_set1_epi8(1);
            __m256i sum16 = _mm256_add_epi16(
                _mm256_add_epi16(_mm256_maddubs_epi16(ones_u8, s0), _mm256_maddubs_epi16(ones_u8, s1)),
                _mm256_add_epi16(_mm256_maddubs_epi16(ones_u8, s2), _mm256_maddubs_epi16(ones_u8, s3))
            );
            int32_t psum = hsum_epi32_avx2(_mm256_madd_epi16(sum16, ones_i16));
            blk_sum += (int64_t)psum * plane_weight;
            plane_weight *= 3;
        }
        total += (double)blk->scale * (double)blk_sum;
    }
    return (float)total;
}

// ============================================================================
// IQ4_XS-style 4-bit Quantized Dot Product Baseline (AVX2)
// ============================================================================

float oz_iq4_dot_avx2(const oz_iq4_block128_t *blocks, const int8_t *x, size_t n_blocks) {
    double total = 0.0;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones_i16 = _mm256_set1_epi16(1);
    // Standard IQ4_NL-like non-linear 4-bit LUT (16 entries)
    const __m256i iq4_lut = _mm256_setr_epi8(
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    );

    for (size_t b = 0; b < n_blocks; ++b) {
        const oz_iq4_block128_t *blk = &blocks[b];
        const int8_t *xb = x + b * 128;

        __m256i q0 = _mm256_loadu_si256((const __m256i *)(blk->qs + 0));
        __m256i q1 = _mm256_loadu_si256((const __m256i *)(blk->qs + 32));

        __m256i w0 = _mm256_shuffle_epi8(iq4_lut, _mm256_and_si256(q0, mask0f));
        __m256i w1 = _mm256_shuffle_epi8(iq4_lut, _mm256_and_si256(_mm256_srli_epi16(q0, 4), mask0f));
        __m256i w2 = _mm256_shuffle_epi8(iq4_lut, _mm256_and_si256(q1, mask0f));
        __m256i w3 = _mm256_shuffle_epi8(iq4_lut, _mm256_and_si256(_mm256_srli_epi16(q1, 4), mask0f));

        __m256i x0 = _mm256_loadu_si256((const __m256i *)(xb + 0));
        __m256i x1 = _mm256_loadu_si256((const __m256i *)(xb + 32));
        __m256i x2 = _mm256_loadu_si256((const __m256i *)(xb + 64));
        __m256i x3 = _mm256_loadu_si256((const __m256i *)(xb + 96));

        // Note: maddubs_epi16 requires unsigned * signed; we bias w or use unpack+madd_epi16
        // Using _mm256_maddubs_epi16 with (w + 128) is standard, or cvtepi8_epi16
        __m256i p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(w0)), _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x0)));
        __m256i p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(w0, 1)), _mm256_cvtepi8_epi16(_mm256_extracti128_si256(x0, 1)));
        __m256i p2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(w1)), _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x1)));
        __m256i p3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(w1, 1)), _mm256_cvtepi8_epi16(_mm256_extracti128_si256(x1, 1)));
        __m256i p4 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(w2)), _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x2)));
        __m256i p5 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(w2, 1)), _mm256_cvtepi8_epi16(_mm256_extracti128_si256(x2, 1)));
        __m256i p6 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(w3)), _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x3)));
        __m256i p7 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(w3, 1)), _mm256_cvtepi8_epi16(_mm256_extracti128_si256(x3, 1)));

        __m256i sum32 = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3)),
            _mm256_add_epi32(_mm256_add_epi32(p4, p5), _mm256_add_epi32(p6, p7))
        );
        int32_t bsum = hsum_epi32_avx2(sum32);
        total += (double)blk->scale * (double)bsum;
    }
    return (float)total;
}

// ============================================================================
// Benchmark Harness
// ============================================================================

double oz_bench_kernel(int kernel_id, const void *blocks, const int8_t *x, size_t n_blocks, int k_planes, int iters, float *out_acc) {
    struct timespec t0, t1;
    volatile float acc = 0.0f;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; ++i) {
        if (kernel_id == 0) {
            acc += oz_k3_dot_scalar((const oz_k3_block128_t *)blocks, x, n_blocks, k_planes);
        } else if (kernel_id == 1) {
            acc += oz_k3_dot_vpsignb_avx2((const oz_k3_block128_t *)blocks, x, n_blocks, k_planes);
        } else if (kernel_id == 2) {
            acc += oz_k3_dot_tmac_avx2((const oz_k3_block128_t *)blocks, x, n_blocks, k_planes);
        } else if (kernel_id == 3) {
            acc += oz_iq4_dot_avx2((const oz_iq4_block128_t *)blocks, x, n_blocks);
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (out_acc) *out_acc = acc;
    return (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
}
