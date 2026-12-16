// Matrix consumes a prepared centered cache [8, width/32, height], packed tags,
// and integer gains [width/128, height]. Q8 activations use a common unit per row.
// Output unit = 1 / (320 * m * 2^24) times the activation unit.
template<bool Embedded> __device__ void project_row(const int* cache, const unsigned char* tags,
                                   const long long* peak, const int* x, const long long* scales, long long* out,
                                   int height,int quarters) {
    int row=128*blockIdx.x+threadIdx.x, b=blockIdx.y;
    int index=b*quarters;
    long long result=0;
    for(int t=0;t<quarters;++t) {
        int a=index+t;
        int sum=__reduce_add_sync(0xffffffff,(int)((const signed char*)x)[32*a+threadIdx.x%32]);
        if(row<height) {
            int flat=t*height+row;
            if(Embedded) {
                result+=peak[(t/4)*height+row]*scales[a]*embedded_dot(cache,flat,height*quarters,x+8*a,sum);
                continue;
            }
            int tag=(tags[flat/2]>>(4*(flat&1)))&15;
            int offset=64*((tag>>1)-3)+(tag&1);
            int y=0;
            #pragma unroll
            for(int j=0;j<8;++j) y=__dp4a(cache[j*height*quarters+flat],x[a*8+j],y);
            result+=peak[(t/4)*height+row]*scales[a]*(2*y+offset*sum);
        }
    }
    if(row<height) out[b*height+row]=9*result;
}

extern "C" __global__ void project(const int* cache,const unsigned char* tags,
    const long long* peak,const int* x,const long long* scales,long long* out,int height,int quarters) {
    project_row<false>(cache,tags,peak,x,scales,out,height,quarters);
}
extern "C" __global__ void project_embedded(const int* cache,const long long* peak,
    const int* x,const long long* scales,long long* out,int height,int quarters) {
    project_row<true>(cache,nullptr,peak,x,scales,out,height,quarters);
}

// Input projection unit 2^-shift / (320 * 13 * 2^24). Convert to Q16.
__device__ __forceinline__ long long q16(long long n,int shift) {
    long long a=n<0?-n:n;
    long long q=((a/4160LL)+(1LL<<(7+shift)))>>(8+shift);
    return n<0?-q:q;
}

// exp(-abs(g)) by 14 fixed-point squarings. Integer long division avoids
// the floating reciprocal that a variable CUDA integer divisor can introduce.
__device__ __forceinline__ long long sigmoid(long long g) {
    constexpr long long one=1LL<<30;
    long long t=g<0?-g:g;
    long long e=t>=(16LL<<16)?0:one-t;
    #pragma unroll
    for(int i=0;i<14;++i) e=(e*e+(one>>1))>>30;
    long long d=one+e, rem=one, value=0;
    #pragma unroll 1
    for(int j=0;j<31;++j) {
        value=(value<<1)+(rem>=d);
        if(rem>=d) rem-=d;
        rem<<=1;
    }
    return g<0 ? one-value : value;
}

extern "C" __global__ void swiglu(const long long* gate,const long long* up,
                                 signed char* x,long long* unit,int* rejected,int shift) {
    __shared__ long long magnitudes[512];
    int lane=threadIdx.x, b=blockIdx.x, index=b*512+lane;
    long long g=q16(gate[index],shift),u=q16(up[index],shift);
    if(g<=-(1LL<<30)||g>=(1LL<<30)||u<=-(1LL<<30)||u>=(1LL<<30)) {
        atomicExch(rejected,1);
        g=u=0;
    }
    long long silu=(g*sigmoid(g)+(1LL<<29))>>30;
    long long h=silu*u;
    long long mag=h<0?-h:h;
    magnitudes[lane]=mag;
    __syncthreads();
    for(int d=256;d;d>>=1) {
        if(lane<d) magnitudes[lane]=max(magnitudes[lane],magnitudes[lane+d]);
        __syncthreads();
    }
    int s=8;
    while(magnitudes[0]>(127LL<<s)) ++s;
    int code=(int)((mag+(1LL<<(s-1)))>>s);
    x[index]=(signed char)(h<0?-code:code);
    if(!lane) unit[b]=1LL<<(s-8);
}
