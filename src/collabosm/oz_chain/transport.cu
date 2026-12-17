// A path in SL(257) over a native residue ring. No fitted gain, normalization,
// transcendental functions, or truncation of coordinates. Timing is host-only.
// The CLI consumes public diagnostics of the K8V5 capture format. The packed
// index coordinates are symbols here. This operator has its own semantics.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using U = uint32_t;
using I = int32_t;
using L = uint64_t;
constexpr int D=256, H=D+1, M=H*H, W=8;
struct Event {
    int8_t k[D];         // native symbols, with no fitted parameter
    uint8_t v[D];
};
static_assert(sizeof(Event)==512);

#define CU(call) do {cudaError_t e_=(call); if(e_!=cudaSuccess) \
    throw std::runtime_error(cudaGetErrorString(e_));} while(0)

// M=0 denotes arithmetic in the natural 32-bit word ring, not saturation.
// The second modulus is 3^19. All operands stay canonical.
template<U P> struct Ring {
    static constexpr U p=P;
    __host__ __device__ static inline U put(I v) {
        if constexpr(!P) return U(v);
        else return v<0 ? P-U(-v) : U(v);
    }
    __host__ __device__ static inline U add(U x,U y) {
        U z=x+y;
        if constexpr(!P) return z;
        else return z>=P ? z-P : z;
    }
    __host__ __device__ static inline U neg(U x) {
        return x==0 ? 0 : P-x;
    }
    __host__ __device__ static inline U mul(U x,U y) {
        if constexpr(!P) return x*y;
        else {
#ifdef __CUDA_ARCH__
            static_assert(P == 1162261467);
            // 2^64 = 15871423597 * 3^19 + 481914817. For a 64-bit
            // dividend the estimate is either exact or short by one.
            L z=L(x)*y;
            U q=U(__umul64hi(z,15871423597ULL));
            U r=U(z)-q*P;
            return r>=P ? r-P : r;
#else
            return U(L(x)*y%P);
#endif
        }
    }
    __host__ __device__ static inline U mac(U a,U x,U y) {
        return add(a,mul(x,y));
    }
};
template<U P>
__device__ __forceinline__ U finalize(long long x) {
    if constexpr(!P) return U(x);
    else {
        static_assert(P == 1162261467);
        // The largest absolute unreduced carry below is less than 2^51.
        const L z=x<0 ? L(-x) : L(x);
        const U q=U(__umul64hi(z,15871423597ULL));
        U r=U(z)-q*P;
        if(r>=P) r-=P;
        return x<0 && r ? P-r : r;
    }
}

template<class R>
__device__ __forceinline__ U reduce(U v) {
    #pragma unroll
    for (int b=16;b;b/=2)
        v=R::add(v,__shfl_xor_sync(0xffffffff,v,b));
    return v;
}

// One warp owns a column of the entire holonomy. Time is local. The
// contraction w_i P_(i-1) is the contextual covector, fed to the dual pass.
template<class R,bool inverse>
__global__ void advance(const Event* data,const int* counts, int stride, U* contexts, U* endpoint) {
    const int lane=threadIdx.x%32, s=blockIdx.y;
    const int c=blockIdx.x*W+threadIdx.x/32;
    if(c>=H) return;
    const int count=counts[s], base=s*stride;
    U* col=endpoint+s*M+c*H;
    U x[8];
    #pragma unroll
    for(int j=0;j<8;++j) x[j]=inverse ? col[j*32+lane] : U(c==j*32+lane);
    U m=inverse ? col[D] : U(c==D);
    for(int j=0;j<count;++j) {
        const int t=base+(inverse ? count-1-j : j);
        const Event& e=data[t];
        U sum=0, v[8];
        long long acc=0;
        #pragma unroll
        for(int b=0;b<8;++b) {
            const int a=b*32+lane;
            v[b]=e.v[a];
            if constexpr(!R::p) sum+=U(e.k[a])*(x[b]-m*v[b]);
            else acc+=(static_cast<long long>(x[b])-static_cast<long long>(m)*v[b])*e.k[a];
        }
        if constexpr(R::p) {
            #pragma unroll
            for(int b=16;b;b/=2) acc+=__shfl_xor_sync(0xffffffff,acc,b);
            sum=finalize<R::p>(acc);
        } else sum=reduce<R>(sum);
        U r=sum;
        if constexpr(inverse) r=R::neg(r);
        else if (!lane && c<D) contexts[t*D+c]=r;
        #pragma unroll
        for(int b=0;b<8;++b) x[b]=R::mac(x[b],v[b],r);
        m=R::add(m,r);
    }
    #pragma unroll
    for(int j=0;j<8;++j) col[j*32+lane]=x[j];
    if(!lane) col[D]=m;
}

// A separate row owner can now read every causal cut. Swapping the
// test probe q=k for any integral query only touches the final pairing.
template<class R>
__global__ void observe(const Event* data,const int* counts,int stride,const U* ctx,U* responses) {
    const int lane=threadIdx.x%32, s=blockIdx.y, d=blockIdx.x*W+threadIdx.x/32;
    if(d>=H) return;
    const int count=counts[s], base=s*stride;
    U x[8]={};
    for(int j=0;j<count;++j) {
        const int t=base+j;
        const Event& e=data[t];
        const U v=d==D?1:e.v[d];
        U o=0;
        long long acc=0;
        #pragma unroll
        for(int b=0;b<8;++b) {
            const int a=b*32+lane;
            x[b]=R::mac(x[b],v,ctx[t*D+a]);
            if constexpr(!R::p) o+=x[b]*U(e.k[a]);
            else acc+=static_cast<long long>(x[b])*e.k[a];
        }
        if constexpr(R::p) {
            #pragma unroll
            for(int b=16;b;b/=2) acc+=__shfl_xor_sync(0xffffffff,acc,b);
            o=finalize<R::p>(acc);
        } else o=reduce<R>(o);
        U result=o;
        if(!lane) responses[t*H+d]=result;
    }
}

// Independent control: multiply on the right, in the opposite temporal
// traversal. No contextual covectors and no column-wise update are used.
template<class R> void right_replay(const Event* e,int n,std::vector<U>& p) {
    p.assign(M,0);
    for(int i=0;i<H;++i) p[i*H+i]=1;
    U w[H];
    for(int i=n-1;i>=0;--i) {
        I b=0;
        for(int k=0;k<D;++k) {
            w[k]=R::put(e[i].k[k]);
            b-=int(e[i].k[k])*int(e[i].v[k]);
        }
        w[D]=R::put(b);
        for(int row=0;row<H;++row) {
            U* x=p.data()+row*H;
            U pv=x[D];
            for(int k=0;k<D;++k) pv=R::mac(pv,x[k],U(e[i].v[k]));
            for(int k=0;k<H;++k) x[k]=R::mac(x[k],pv,w[k]);
        }
    }
}

// Direct physical replay of a query at an arbitrary cut, with no stored
// matrix or contextual keys. It covers an arbitrary chronological path.
template<class R>
void verify_query(const Event* events,int end,const U* answer) {
    U x[D], mass=0;
    for(int i=0;i<D;++i) x[i]=R::put(events[end].k[i]);
    for(int t=0;t<=end;++t) {
        U z=0;
        for(int i=0;i<D;++i) {
            U delta=R::add(x[i],R::neg(R::mul(mass,events[t].v[i])));
            z=R::mac(z,R::put(events[t].k[i]),delta);
        }
        for(int i=0;i<D;++i) x[i]=R::mac(x[i],z,events[t].v[i]);
        mass=R::add(mass,z);
    }
    if(answer[D]!=mass) throw std::runtime_error("vertical mismatch");
    for(int i=0;i<D;++i)
        if(R::add(x[i],R::neg(R::put(events[end].k[i])))!=answer[i])
            throw std::runtime_error("horizontal mismatch");
}

template<class T> struct Buf {
    T* x=nullptr;
    explicit Buf(size_t n) { CU(cudaMalloc(&x,sizeof(T)*n)); }
    ~Buf(){cudaFree(x);}
    Buf(const Buf&)=delete;
    Buf& operator=(const Buf&)=delete;
    void upload(const std::vector<T>& a){ CU(cudaMemcpy(x,a.data(),sizeof(T)*a.size(),cudaMemcpyHostToDevice)); }
    void pull(std::vector<T>& a){ CU(cudaMemcpy(a.data(),x,sizeof(T)*a.size(),cudaMemcpyDeviceToHost)); }
};

template<class Call> long long timing(Call f) {
    cudaEvent_t a,b;
    CU(cudaEventCreate(&a)); CU(cudaEventCreate(&b));
    long long t[7];
    f();
    CU(cudaDeviceSynchronize());
    for(int j=0;j<7;++j) {
        CU(cudaEventRecord(a)); f(); CU(cudaEventRecord(b)); CU(cudaEventSynchronize(b));
        float ms=0;
        CU(cudaEventElapsedTime(&ms,a,b));
        t[j]=static_cast<long long>(ms*1000000.0f+0.5f);
    }
    CU(cudaEventDestroy(a)); CU(cudaEventDestroy(b));
    std::sort(t,t+7);
    return t[3];
}

#ifdef OZ_FOLD_CUTS
#include "cuts.cuh"
#endif
#ifdef OZ_RECOVER
#include "recovery.cuh"
#endif

#ifdef OZ_LIFT
#include "lift.cuh"
#endif

#ifdef OZ_ORDER
#include "order.cuh"
#endif

template<U P> void run(const std::vector<Event>& h, const std::vector<int>& counts, int stride) {
    using R=Ring<P>;
    const int streams=counts.size(), size=streams*stride;
    Buf<Event> dev(size);
    Buf<int> ns(streams);
    Buf<U> ctx(size*D), endpoint(streams*M), y(size*H);
    dev.upload(h);
    ns.upload(counts);
    dim3 grid((H+W-1)/W,streams);
    auto f=[&](){
        advance<R,false><<<grid,W*32>>>(dev.x,ns.x,stride,ctx.x,endpoint.x);
        CU(cudaGetLastError());
    };
    auto g=[&](){
        observe<R><<<grid,W*32>>>(dev.x,ns.x,stride,ctx.x,y.x);
        CU(cudaGetLastError());
    };
    const auto fp=timing(f), gp=timing(g), combined=timing([&](){f();g();});
    std::vector<U> got(streams*M), results(size*H), ref;
    endpoint.pull(got);
    y.pull(results);
    advance<R,true><<<grid,W*32>>>(dev.x,ns.x,stride,nullptr,endpoint.x);
    CU(cudaGetLastError());
    std::vector<U> undo(streams*M);
    endpoint.pull(undo);
    long long words=0,ids=0,reads=0,events=0;
    uint64_t sum=0;
    for(int s=0;s<streams;++s){
        int n=counts[s]; events+=n;
        auto e=h.data()+s*stride;
        right_replay<R>(e,n,ref);
        for(int a=0;a<H;++a) for(int b=0;b<H;++b){
            const int k=s*M+b*H+a;
            if(got[k]!=ref[a*H+b]) throw std::runtime_error("right replay mismatch");
            if(undo[k]!=U(a==b)) throw std::runtime_error("inverse mismatch");
            sum=(sum^got[k])*1099511628211ULL;
            ++words; ++ids;
        }
        for(int t=0;t<n;++t) {
            if(n>512 && t!=0 && t!=n-1 && t!=n/2 && t%257) continue;
            verify_query<R>(e,t,results.data()+(s*stride+t)*H);
            reads+=H;
        }
    }
    std::printf("{\"operator\":\"integral_transvection\",\"width\":256,\"modulus\":%llu,"
                "\"windows\":%d,\"events\":%lld,\"column_entries\":%lld,\"identity_entries\":%lld,"
                "\"query_components\":%lld,\"query\":\"key_probe\",\"forward_ns\":%lld,"
                "\"read_ns\":%lld,\"combined_ns\":%lld,\"median_repeats\":7,\"digest\":\"%016llx\"}\n",
                P?static_cast<unsigned long long>(P):4294967296ULL,streams,events,words,ids,
                reads,fp,gp,combined,static_cast<unsigned long long>(sum));
    std::fflush(stdout);
#ifdef OZ_FOLD_CUTS
    cuts<R>(h,counts,stride,dev.x,ns.x,ctx.x,got);
#endif
#ifdef OZ_RECOVER
    recover_test<R>(h,counts,stride,dev.x,ns.x);
#endif
}

void take(void* p,size_t n) {
    if(std::fread(p,1,n,stdin)!=n) throw std::runtime_error("short trace");
}
void main_run(bool dual) {
    constexpr int max_rows=512;
    int streams=0;
    take(&streams,4);
    if(streams<1 || streams>64) throw std::runtime_error("bad record count");
    std::vector<int> counts(streams);
    std::vector<Event> h(max_rows*streams);
    for(int s=0;s<streams;++s) {
        take(&counts[s],4);
        if(counts[s]<1 || counts[s]>max_rows) throw std::runtime_error("bad extent");
        unsigned char ref[2048]; take(ref,sizeof ref); // ABI-specific float inputs are not consumed.
        for(int t=0;t<counts[s];++t) {
            Event& e=h[s*max_rows+t];
            int id=0; uint8_t k[272],v[192];
            take(&id,4);take(k,sizeof k);take(v,sizeof v);
            if(id<0) throw std::runtime_error("masked entry");
            for(int i=0;i<D;++i){
                const int r=i%32;
                e.k[i]=int8_t(k[34*(i/32)+2+r]);
                auto w=v+24*(i/32);
                e.v[i]=((w[8+r%16]>>(r>=16?4:0))&15) | (((w[4+r/8]>>(r%8))&1)<<4);
            }
        }
    }
    if(std::fgetc(stdin)!=EOF) throw std::runtime_error("bad EOF");
#ifdef OZ_ORDER
    if(dual) throw std::runtime_error("OZ_ORDER uses native signed arithmetic");
    order_run(h,counts,max_rows);
#elif defined(OZ_LIFT)
    if(dual) throw std::runtime_error("OZ_LIFT already includes both controls");
    lift_run(h,counts,max_rows);
#else
    run<0>(h,counts,max_rows);
    if(dual) run<1162261467>(h,counts,max_rows);
#endif
}
} // namespace

int main(int argc,char** argv) {
    try {
        if(argc>2 || (argc==2 && std::string(argv[1])!="--both")) return 2;
        main_run(argc==2);return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"transport: %s\n",e.what());return 1;
    }
}
