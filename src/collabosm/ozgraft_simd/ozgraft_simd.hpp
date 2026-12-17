#pragma once
// Clean header-only C++17 / AVX2 implementation of:
// - Power-of-2 K3 4-Trit / Bit-Sliced (32 B/plane, 68 B/128 for K=2, 100 B/128 for K=3)
// - Integer H128 Walsh-Hadamard (walsh4 butterfly, H128(H128(x)) = 128 * x, 0 floats)
// - AVX2 VPSIGNB (_mm256_sign_epi8, 32 trits/cycle, zero multipliers)
// - T-MAC VPSHUFB (_mm256_shuffle_epi8) 4-trit / 2-nibble LUT

#include <cstdint>
#include <cstddef>
#include <immintrin.h>

namespace ozgraft_simd {

struct alignas(4) K2Block128 {
    float scale;
    uint8_t planes[2][32];
}; // 68 B / 128

struct alignas(4) K3Block128 {
    float scale;
    uint8_t planes[3][32];
}; // 100 B / 128

inline int32_t hsum_epi32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i sum128 = _mm_add_epi32(lo, hi);
    __m128i hi64 = _mm_unpackhi_epi64(sum128, sum128);
    __m128i sum64 = _mm_add_epi32(sum128, hi64);
    __m128i hi32 = _mm_shuffle_epi32(sum64, _MM_SHUFFLE(1, 1, 1, 1));
    __m128i sum32 = _mm_add_epi32(sum64, hi32);
    return _mm_cvtsi128_si32(sum32);
}

inline void h128_i32_avx2(const int32_t* in, int32_t* out) {
    __m256i v[16];
    for (int i = 0; i < 16; ++i) {
        v[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i * 8));
    }
    const __m256i sign_odd = _mm256_setr_epi32(1, -1, 1, -1, 1, -1, 1, -1);
    const __m256i sign_2   = _mm256_setr_epi32(1, 1, -1, -1, 1, 1, -1, -1);
    const __m256i sign_4   = _mm256_setr_epi32(1, 1, 1, 1, -1, -1, -1, -1);

    for (int i = 0; i < 16; ++i) {
        __m256i x = v[i];
        __m256i p1 = _mm256_shuffle_epi32(x, _MM_SHUFFLE(2, 3, 0, 1));
        x = _mm256_add_epi32(_mm256_sign_epi32(x, sign_odd), p1);
        __m256i p2 = _mm256_shuffle_epi32(x, _MM_SHUFFLE(1, 0, 3, 2));
        x = _mm256_add_epi32(_mm256_sign_epi32(x, sign_2), p2);
        __m256i p4 = _mm256_permute2x128_si256(x, x, 0x01);
        x = _mm256_add_epi32(_mm256_sign_epi32(x, sign_4), p4);
        v[i] = x;
    }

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
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i * 8), v[i]);
    }
}

inline __m256i unpack_8bytes_to_32trits(uint64_t packed8) {
    __m128i v64 = _mm_cvtsi64_si128(static_cast<int64_t>(packed8));
    __m256i v = _mm256_broadcastq_epi64(v64);
    const __m256i rep_shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
        4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7
    );
    v = _mm256_shuffle_epi8(v, rep_shuf);
    const __m256i mask03 = _mm256_set1_epi8(0x03);
    const __m256i mask_odd = _mm256_set1_epi16(static_cast<short>(0xFF00));
    __m256i t0 = _mm256_and_si256(v, mask03);
    __m256i t1 = _mm256_and_si256(_mm256_srli_epi16(v, 2), mask03);
    __m256i t2 = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask03);
    __m256i t3 = _mm256_and_si256(_mm256_srli_epi16(v, 6), mask03);

    __m256i b01 = _mm256_blendv_epi8(t0, t1, mask_odd);
    __m256i b23 = _mm256_blendv_epi8(t2, t3, mask_odd);
    __m256i codes = _mm256_blend_epi16(b01, b23, 0xAA);

    const __m256i trit_lut = _mm256_setr_epi8(
        0, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    );
    return _mm256_shuffle_epi8(trit_lut, codes);
}

inline float k3_dot_vpsignb_avx2(const void* blocks, const int8_t* x, size_t n_blocks, int k_planes) {
    double total = 0.0;
    const auto* ptr = static_cast<const uint8_t*>(blocks);
    const size_t block_stride = (k_planes == 2) ? sizeof(K2Block128) : sizeof(K3Block128);
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i ones_i16 = _mm256_set1_epi16(1);

    for (size_t b = 0; b < n_blocks; ++b) {
        const auto* blk = reinterpret_cast<const K3Block128*>(ptr + b * block_stride);
        const int8_t* xb = x + b * 128;

        __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 0));
        __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 32));
        __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 64));
        __m256i x3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 96));

        int64_t blk_sum = 0;
        int64_t plane_weight = 1;

        for (int k = 0; k < k_planes; ++k) {
            const auto* p64 = reinterpret_cast<const uint64_t*>(blk->planes[k]);
            __m256i s0 = _mm256_sign_epi8(x0, unpack_8bytes_to_32trits(p64[0]));
            __m256i s1 = _mm256_sign_epi8(x1, unpack_8bytes_to_32trits(p64[1]));
            __m256i s2 = _mm256_sign_epi8(x2, unpack_8bytes_to_32trits(p64[2]));
            __m256i s3 = _mm256_sign_epi8(x3, unpack_8bytes_to_32trits(p64[3]));

            __m256i sum16 = _mm256_add_epi16(
                _mm256_add_epi16(_mm256_maddubs_epi16(ones_u8, s0), _mm256_maddubs_epi16(ones_u8, s1)),
                _mm256_add_epi16(_mm256_maddubs_epi16(ones_u8, s2), _mm256_maddubs_epi16(ones_u8, s3))
            );
            int32_t psum = hsum_epi32_avx2(_mm256_madd_epi16(sum16, ones_i16));
            blk_sum += static_cast<int64_t>(psum) * plane_weight;
            plane_weight *= 3;
        }
        total += static_cast<double>(blk->scale) * static_cast<double>(blk_sum);
    }
    return static_cast<float>(total);
}

} // namespace ozgraft_simd
