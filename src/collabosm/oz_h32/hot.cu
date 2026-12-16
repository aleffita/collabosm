// Hot representation, SoA [word, row]. One warp per H32 source at cache fill.
// Input: K2 or K3 signed reconstructed trits [-13,13]. Caller validates bounds.
__device__ __forceinline__ int walsh(int z) {
    #pragma unroll
    for(int d=1;d<32;d*=2) {
        int peer=__shfl_xor_sync(0xffffffff,z,d);
        z=(threadIdx.x&d)?peer-z:z+peer;
    }
    return z;
}

__device__ __forceinline__ unsigned pack4(int z) {
    unsigned v=z&255;
    v|=__shfl_down_sync(0xffffffff,v,1)<<8;
    v|=__shfl_down_sync(0xffffffff,v,2)<<16;
    return v;
}

extern "C" __global__ void prepare(const signed char* w,int* planes,int* quotient,
                                  unsigned char* descriptor,int rows) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, row=i/32, t=i%32;
    if(row>=rows) return;
    int z=walsh(w[i]);
    int total=__shfl_sync(0xffffffff,z,0);
    unsigned a=0;
    #pragma unroll
    for(int d=1;d<32;d*=2) {
        int b=__shfl_sync(0xffffffff,z,d);
        if(((total-b)/2)&1) a|=d;
    }
    int r=total&3;
    int chi=1-2*(__popc(a&t)&1);
    int q=(z-(r-1)-chi)/4;
    unsigned lo=pack4(z&127),hi=pack4(z>>7),packed=pack4(q);
    if(t==0) descriptor[row]=(r<<5)|a;
    if(t%4==0) {
        planes[(t/4)*rows+row]=(int)lo;
        planes[(8+t/4)*rows+row]=(int)hi;
        quotient[(t/4)*rows+row]=(int)packed;
    }
}

// Activation H32 is paid on every candidate launch, reused across all rows in the CTA.
template<bool One>
__device__ void hot(const int* cache,const unsigned char* descriptor,const int* x,int* out,int rows) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    int b=blockIdx.y;
    __shared__ int hx[32];
    if(One) {
        if(threadIdx.x<32) hx[threadIdx.x]=walsh(((const signed char*)x)[32*b+threadIdx.x]);
        __syncthreads();
    }
    if(row>=rows) return;
    int lo=0,hi=0;
    #pragma unroll
    for(int j=0;j<8;++j) {
        int v=x[b*8+j];
        lo=__dp4a(cache[j*rows+row],v,lo);
        if(!One) hi=__dp4a(cache[(8+j)*rows+row],v,hi);
    }
    if(One) {
        int code=descriptor[row];
        out[b*rows+row]=4*lo+((code>>5)-1)*hx[0]+hx[code&31];
    } else {
        out[b*rows+row]=lo+128*hi;
    }
}

extern "C" __global__ void pair(const int* p,const unsigned char* d,const int* x,int* out,int rows) {
    hot<false>(p,d,x,out,rows);
}
extern "C" __global__ void single(const int* p,const unsigned char* d,const int* x,int* out,int rows) {
    hot<true>(p,d,x,out,rows);
}
