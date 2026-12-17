#include "dot.cuh"
// One warp per row, one lane per request. A pair of rings stages the encoded
// quarters and activation words. Warp barriers, not a forecast, retire readers.
namespace oz32 {
template<int K>
__device__ __forceinline__ int load(const unsigned char* b, int q, int lane) {
    int v=0;
    #pragma unroll
    for(int k=K-1;k>=0;--k) {
        unsigned byte=b[4+32*k+8*(q%4)+lane/4];
        int code=(byte>>(2*(lane%4)))&3;
        v=3*v+(code==1)-(code==2);
    }
    return v;
}

template<int K, int Depth>
__device__ void run(const unsigned char* weights, const int* x, const unsigned short* ds,
                    Term* output, int blocks, int batch) {
    if (blockDim.x!=32 || batch<1 || batch>32 || blocks<1) return;
    const int lane=threadIdx.x, n=blocks*4;
    const unsigned char* row=weights+(long long)blockIdx.x*blocks*(4+32*K);
    __shared__ int encoded[Depth][32];
    __shared__ unsigned scales[Depth];
    __shared__ int acts[Depth][8][32];
    __shared__ Tile tile[Depth];
    for(int step=0; step<n+Depth-1; ++step) {
        const int wr=step%Depth;
        if(step<n) {
            const unsigned char* b=row+(step/4)*(4+32*K);
            encoded[wr][lane]=load<K>(b,step,lane);
            if(lane==0) scales[wr]=*(const unsigned*)b;
            if(lane<batch) {
                #pragma unroll
                for(int j=0;j<8;++j) acts[wr][j][lane]=x[(step*8+j)*batch+lane];
            }
        }
        __syncwarp();
        int q=step-Depth+1;
        if(q<0) continue;
        int rd=q%Depth;
        int z=encoded[rd][lane];
        #pragma unroll
        for(int d=1;d<32;d*=2) {
            int peer=__shfl_xor_sync(0xffffffff,z,d);
            z=(lane&d)?peer-z:z+peer;
        }
        unsigned low=z&127, high=(z>>7)&255;
        #pragma unroll
        for(int d=1;d<=2;d*=2) {
            low |= __shfl_down_sync(0xffffffff,low,d)<<(8*d);
            high |= __shfl_down_sync(0xffffffff,high,d)<<(8*d);
        }
        if(lane%4==0) {
            tile[rd].low[lane/4]=(int)low;
            tile[rd].high[lane/4]=(int)high;
        }
        __syncwarp();
        if(lane<batch) {
            int a[8];
            #pragma unroll
            for(int j=0;j<8;++j) a[j]=acts[rd][j][lane];
            int raw=dot(tile[rd],(const signed char*)a);
            output[((long long)blockIdx.x*n+q)*batch+lane]=scale(raw,scales[rd],ds[q*batch+lane]);
        }
        __syncwarp();
    }
}
}
#define ENTRY(K,D) extern "C" __global__ void oz_k##K##_d##D(const unsigned char* w, const int* x, const unsigned short* ds, oz32::Term* out, int blocks, int batch) { oz32::run<K,D>(w,x,ds,out,blocks,batch); }
ENTRY(2,1)
ENTRY(3,1)
ENTRY(2,3)
ENTRY(3,3)
