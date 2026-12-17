// Integral wall decisions for all 512 Walsh characters and every
// integer threshold. For current character v and last side d, the
// exact side at c is sign(v-c) unless v=c. In that case use d.
// A tile is composable by the same rule, with 2 denoting an open tie.
constexpr int N=2*D, Segment=32;
__device__ __forceinline__ I side(I x) {return (x>0)-(x<0);}
__device__ __forceinline__ I threshold(int s,int t,int j) {
    return (j*97+t*73+s*137)%257-128;
}
__device__ __forceinline__ U encode(I v,I d,I c){
    I a=v?side(v):d, b=v!=c?side(v-c):d;
    return (U(v+65536)<<6)|(U(a+1)<<4)|(U(b+1)<<2)|U(d+1);
}

template<bool parallel>
__global__ void characters(const Event* input,const int* sizes,int stride,U* output,U* tails) {
    const int j=threadIdx.x,s=blockIdx.y,b=blockIdx.x;
    const int begin=parallel?Segment*b:0;
    const int limit=parallel?min(sizes[s],begin+Segment):sizes[s];
    if(begin>=limit) return;
    I v=0,d=0;
    __shared__ I scratch[2][N];
    for(int t=begin;t<limit;++t) {
        const Event& e=input[s*stride+t];
        I a=j<D ? I(e.k[j]) : I(e.v[j-D]);
        #pragma unroll
        for(int mask=1;mask<32;mask*=2){
            I x=__shfl_xor_sync(0xffffffff,a,mask);
            a=j&mask ? x-a : x+a;
        }
        #pragma unroll
        for(int k=0;k<4;++k) {
            const int mask=32<<k;
            scratch[k%2][j]=a;
            __syncthreads();
            I x=scratch[k%2][j^mask];
            a=j&mask ? x-a : x+a;
        }
        if(parallel && t==begin) d=2;
        else if(a!=v) d=side(v-a);
        v=a;
        output[(s*stride+t)*N+j]=encode(v,d,threshold(s,t,j));
    }
    if(parallel) tails[(s*gridDim.x+b)*N+j]=encode(v,d,0);
}

// A block reads immutable tile tails. Tiles and their repairs can be
// issued in arbitrary order within their respective waves.
__global__ void fill_ties(const int* sizes,int stride,U* output,const U* tails){
    const int j=threadIdx.x,s=blockIdx.y,b=blockIdx.x;
    const int begin=Segment*b,limit=min(sizes[s],begin+Segment);
    if(begin>=limit) return;
    const U first=output[(s*stride+begin)*N+j];
    const I v=I(first>>6)-65536;
    I d=side(-v);
    for(int k=b-1;k>=0;--k){
        U code=tails[(s*gridDim.x+k)*N+j];
        I u=I(code>>6)-65536;
        if(u!=v){d=side(u-v);break;}
        if((code&3U)!=3U){d=I(code&3U)-1;break;}
    }
    for(int t=begin;t<limit;++t){
        U& r=output[(s*stride+t)*N+j];
        if((r&3U)!=3U) break;
        r=encode(v,d,threshold(s,t,j));
    }
}

void order_run(const std::vector<Event>& h,const std::vector<int>& ns,int stride) {
    const int streams=ns.size(),nt=(stride+Segment-1)/Segment;
    Buf<Event> input(h.size());
    Buf<int> counts(streams);
    Buf<U> out(streams*stride*N),tails(streams*nt*N);
    input.upload(h);counts.upload(ns);
    auto linear=[&](){
        characters<false><<<dim3(1,streams),N>>>(input.x,counts.x,stride,out.x,nullptr);
        CU(cudaGetLastError());
    };
    auto tiled=[&](){
        characters<true><<<dim3(nt,streams),N>>>(input.x,counts.x,stride,out.x,tails.x);
        CU(cudaGetLastError());
        fill_ties<<<dim3(nt,streams),N>>>(counts.x,stride,out.x,tails.x);
        CU(cudaGetLastError());
    };
    std::vector<U> ref(streams*stride*N),got(ref.size());
    const long long direct=timing(linear);
    out.pull(ref);
    const long long cut=timing(tiled);
    out.pull(got);
    for(int s=0;s<streams;++s){
        for(int i=s*stride*N;i<(s*stride+ns[s])*N;++i){
            if(ref[i]!=got[i] || (got[i]&3U)==3U)
                throw std::runtime_error("noncausal tile result");
        }
    }
    if(std::fwrite(&direct,8,1,stdout)!=1 || std::fwrite(&cut,8,1,stdout)!=1)
        throw std::runtime_error("short metrics");
    for(int s=0;s<streams;++s){
        size_t n=size_t(ns[s])*N;
        if(std::fwrite(got.data()+s*stride*N,4,n,stdout)!=n)
            throw std::runtime_error("short output");
    }
}
