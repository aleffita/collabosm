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
// Every pair of distinct H32 rows differs at 16 coordinates. For K3 the
// transformed diameter is <=416; all entries share parity. Two rows/byte.
extern "C" __global__ void prepare_offset(const signed char* w, int* cache,
                                          unsigned char* code,int rows) {
    __shared__ unsigned tags[4];
    int i=blockIdx.x*128+threadIdx.x, row=i/32, t=i%32;
    int z=walsh(row<rows ? w[i] : 0);
    int top=__reduce_max_sync(0xffffffff,z);
    int p=z&1;
    // max z is in [64*g,64*g+63] for nonnegative maxima; for a
    // negative maximum the absolute K3 bound is enough.
    int bin=max(0,top)>>6;
    int offset=p+64*(bin-3);
    unsigned packed=pack4((z-offset)/2);
    if(t==0) tags[threadIdx.x/32]=2*bin+p;
    if(row<rows && t%4==0) cache[(t/4)*rows+row]=(int)packed;
    __syncthreads();
    if(threadIdx.x<2) {
        int j=threadIdx.x*2, index=2*blockIdx.x+threadIdx.x;
        if(index*2<rows) code[index]=tags[j]|(tags[j+1]<<4);
    }
}
extern "C" __global__ void centered(const int* cache, const unsigned char* code,
                                   const int* x,int* out,int rows) {
    int row=blockIdx.x*128+threadIdx.x,b=blockIdx.y;
    int sum=__reduce_add_sync(0xffffffff, (int)((const signed char*)x)[32*b+threadIdx.x%32]);
    if(row>=rows) return;
    int tag=(code[row/2]>>(4*(row&1)))&15;
    int offset=(tag&1)+64*((tag>>1)-3);
    int y=0;
    #pragma unroll
    for(int j=0;j<8;++j) y=__dp4a(cache[j*rows+row],x[8*b+j],y);
    out[b*rows+row]=2*y+offset*sum;
}

// q_t mod 2 is affine on five bits. The first four low bits are redundant
// because q[t]^q[t+4]^q[t+8]^q[t+12] is even for each t=0..3.
extern "C" __global__ void embed(int* cache,const unsigned char* tags,int rows) {
    int row=128*blockIdx.x+threadIdx.x;
    if(row>=rows) return;
    unsigned tag=(tags[row/2]>>(4*(row&1)))&15;
    cache[row]=(cache[row]&0xfefefefeu)|((tag*0x00204081u)&0x01010101u);
}

__device__ __forceinline__ int embedded_dot(const int* cache,int row,int rows,
                                            const int* x,int sum) {
    unsigned first=cache[row];
    int tag=((first&0x01010101u)*0x01020408u)>>24;
    int offset=64*((tag>>1)-3)+(tag&1);
    int low=cache[rows+row]^cache[2*rows+row]^cache[3*rows+row];
    int v=(first&0xfefefefeu)|(low&0x01010101u);
    int y=__dp4a(v,x[0],0);
    #pragma unroll
    for(int j=1;j<8;++j) y=__dp4a(cache[j*rows+row],x[j],y);
    return 2*y+offset*sum;
}

extern "C" __global__ void embedded(const int* cache,const int* x,int* out,int rows) {
    int row=blockIdx.x*128+threadIdx.x, b=blockIdx.y;
    int sum=__reduce_add_sync(0xffffffff,(int)((const signed char*)x)[32*b+threadIdx.x%32]);
    if(row<rows) out[b*rows+row]=embedded_dot(cache,row,rows,x+b*8,sum);
}
