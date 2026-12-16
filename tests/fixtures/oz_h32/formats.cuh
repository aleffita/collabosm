template<int K_PLANES, int STRIDE>
struct OzAlignedW {
    int32_t w_i8x4[8];
    float scale;
};

template<int K_PLANES, int STRIDE>
__device__ __forceinline__ OzAlignedW<K_PLANES, STRIDE> oz_aligned_load(const uint8_t* row, int kbx, int iqs) {
    const uint8_t* blk = row + static_cast<size_t>(kbx) * STRIDE;
    OzAlignedW<K_PLANES, STRIDE> out;
    memcpy(&out.scale, blk, sizeof(float));
    int32_t p3 = 1;
    int32_t acc_w[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int k = 0; k < K_PLANES; ++k) {
        const uint8_t* plane = blk + 4 + k * 32 + iqs * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint8_t b = plane[i];
            uint32_t packed4 = 0;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                uint32_t c = (b >> (t * 2)) & 3u;
                int8_t tv = (c == 1u) ? 1 : (c == 2u ? -1 : 0);
                int8_t prev = static_cast<int8_t>((acc_w[i] >> (t * 8)) & 0xFF);
                int8_t nv = static_cast<int8_t>(prev + tv * p3);
                packed4 |= (static_cast<uint32_t>(static_cast<uint8_t>(nv)) << (t * 8));
            }
            acc_w[i] = static_cast<int32_t>(packed4);
        }
        p3 *= 3;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) out.w_i8x4[i] = acc_w[i];
    return out;
}

template<int K_PLANES, int STRIDE>
__device__ __forceinline__ float oz_aligned_apply(const OzAlignedW<K_PLANES, STRIDE>& w, const block_q8_1* bq8_1, int iqs) {
    const block_q8_1* y = bq8_1 + iqs;
    float xf[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) xf[i] = static_cast<float>(y->qs[i]);
    #pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        #pragma unroll
        for (int i = 0; i < 32; i += (stride << 1)) {
            #pragma unroll
            for (int j = 0; j < stride; ++j) {
                float a = xf[i + j], b = xf[i + j + stride];
                xf[i + j] = a + b;
                xf[i + j + stride] = a - b;
            }
        }
    }
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int32_t w4 = w.w_i8x4[i];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            int8_t wt = static_cast<int8_t>((w4 >> (t * 8)) & 0xFF);
            acc = fmaf(static_cast<float>(wt), xf[i * 4 + t], acc);
        }
    }
    return acc * 0.176776695f * __half2float(__low2half(y->ds)) * w.scale;
}

template<> struct Fmt<48> { static constexpr int qk = 128, ipb = 4, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return oz_aligned_apply<2, 68>(oz_aligned_load<2, 68>(static_cast<const uint8_t*>(v), kbx, iqs), y, iqs);
    } };
template<> struct Fmt<49> { static constexpr int qk = 128, ipb = 4, step = 1;
    __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {
        return oz_aligned_apply<3, 100>(oz_aligned_load<3, 100>(static_cast<const uint8_t*>(v), kbx, iqs), y, iqs);
    } };

template<> inline constexpr bool kSplit<48> = true;
template<> struct Split<48> {
    using W = OzAlignedW<2, 68>;
    template<bool STAGE_GRID = false>
    __device__ static W load(const uint8_t* row, int kbx, int iqs, const uint32_t* = nullptr) {
        return oz_aligned_load<2, 68>(row, kbx, iqs);
    }
    __device__ static float apply(const W& w, const block_q8_1* x, int iqs) {
        return oz_aligned_apply<2, 68>(w, x, iqs);
    }
};
template<> inline constexpr bool kSplit<49> = true;
template<> struct Split<49> {
    using W = OzAlignedW<3, 100>;
    template<bool STAGE_GRID = false>
    __device__ static W load(const uint8_t* row, int kbx, int iqs, const uint32_t* = nullptr) {
        return oz_aligned_load<3, 100>(row, kbx, iqs);
    }
    __device__ static float apply(const W& w, const block_q8_1* x, int iqs) {
        return oz_aligned_apply<3, 100>(w, x, iqs);
    }
};