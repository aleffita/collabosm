#pragma once
// Unnormalized H32. Transform the smaller operand so two signed byte planes suffice.
namespace oz32 {
struct Tile {
    int low[8], high[8];
};

__device__ __forceinline__ Tile transform(const int* packed) {
    int w[32];
    #pragma unroll
    for (int i=0; i<32; ++i)
        w[i] = (signed char)((unsigned)packed[i/4] >> (8*(i%4)));
    #pragma unroll
    for (int d=1; d<32; d*=2) {
        #pragma unroll
        for (int i=0; i<32; ++i) if (!(i&d)) {
            int a=w[i], b=w[i+d];
            w[i]=a+b;
            w[i+d]=a-b;
        }
    }
    Tile t;
    #pragma unroll
    for (int i=0; i<8; ++i) {
        unsigned lo=0, hi=0;
        #pragma unroll
        for (int j=0; j<4; ++j) {
            int z=w[4*i+j]; // |z| <= 416. Euclidean low limb in [0,127].
            lo |= (unsigned)(z&127) << (8*j);
            hi |= (unsigned)((z>>7)&255) << (8*j);
        }
        t.low[i]=(int)lo;
        t.high[i]=(int)hi;
    }
    return t;
}

__device__ __forceinline__ int dot(const Tile& t, const signed char* x) {
    int lo=0, hi=0;
    #pragma unroll
    for (int i=0; i<8; ++i) {
        unsigned a=0;
        #pragma unroll
        for (int j=0; j<4; ++j)
            a |= (unsigned)(unsigned char)x[i*4+j] << (8*j);
        lo=__dp4a(t.low[i], (int)a, lo);
        hi=__dp4a(t.high[i], (int)a, hi);
    }
    return lo+128*hi;
}

// Exact coefficient times 2^exponent / sqrt(32); reserved exponent for non-finite input.
struct Term { long long coefficient; int exponent; int raw; };
__device__ __forceinline__ Term scale(int raw, unsigned w, unsigned x) {
    int ew=(w>>23)&255, ex=(x>>10)&31;
    if (ew==255 || ex==31) return {0, 1024, raw};
    long long m=(w&8388607) | (ew?8388608:0);
    m *= (x&1023) | (ex?1024:0);
    return {((w>>31)^(x>>15)?-m:m)*raw, (ew?ew:1)+(ex?ex:1)-175, raw};
}
} // namespace oz32
