// Include from transport.cu with -DOZ_LIFT. The complete product of the
// pairwise coprime channels exceeds twice the worst-case integer endpoint.
// Two fixed channels are additional independent controls, never used to
// round, divide or rescale a coordinate. D is the captured half-width.
struct Channel {
    U p;
    L reciprocal;
    __device__ __forceinline__ U apply(long long a) const {
        if(!p) return U(a);
        const L z=a<0 ? L(-a) : L(a);
        const U q=U(__umul64hi(z,reciprocal));
        U r=U(z)-q*p;
        if(r>=p) r-=p;
        return a<0 && r ? p-r : r;
    }
};

constexpr int F=2*D+2;

template<bool inverse>
__global__ void lattice(const Event* events,const int* counts,int stride,
                        const Channel* channels,int nchan,U* state) {
    const int s=blockIdx.y,lane=threadIdx.x%32;
    const int ch=blockIdx.x*W+threadIdx.x/32;
    if(ch>=nchan) return;
    const Channel ring=channels[ch];
    U* out=state+(s*nchan+ch)*F;
    U x[8],y[8];
    #pragma unroll
    for(int j=0;j<8;++j) {
        x[j]=inverse ? out[j*32+lane] : 0;
        y[j]=inverse ? out[D+j*32+lane] : 0;
    }
    U r=inverse ? out[2*D] : 1;
    U m=inverse ? out[2*D+1] : 1;
    const int n=counts[s];
    for(int t=0;t<n;++t) {
        const Event& a=events[s*stride+(inverse ? n-1-t : t)];
        I k[8],v[8], norm=0;
        long long cross=0;
        #pragma unroll
        for(int j=0;j<8;++j) {
            k[j]=a.k[j*32+lane];
            v[j]=a.v[j*32+lane];
            norm+=k[j]*k[j]+v[j]*v[j];
            cross+=static_cast<long long>(x[j])*k[j]+static_cast<long long>(y[j])*v[j];
        }
        #pragma unroll
        for(int b=16;b;b/=2) {
            cross+=__shfl_xor_sync(0xffffffff,cross,b);
            norm+=__shfl_xor_sync(0xffffffff,norm,b);
        }
        // A bound below 2^56 holds before each modular reduction.
        const long long z=ring.apply(r-2*cross+static_cast<long long>(m)*norm);
        const long long c=inverse ? -z : z;
        #pragma unroll
        for(int j=0;j<8;++j) {
            x[j]=ring.apply(x[j]+c*k[j]);
            y[j]=ring.apply(y[j]+c*v[j]);
        }
        m=ring.apply(m+c);
        r=ring.apply(r+c*norm);
    }
    #pragma unroll
    for(int j=0;j<8;++j) {
        out[j*32+lane]=x[j];
        out[D+j*32+lane]=y[j];
    }
    if(!lane){ out[2*D]=r;out[2*D+1]=m; }
}

bool is_prime(U p) {
    if(p<2 || p%2==0) return p==2;
    for(U b=3;b<=p/b;b+=2) if(p%b==0) return false;
    return true;
}

void send_bytes(const void* p,size_t n){
    if(std::fwrite(p,1,n,stdout)!=n) throw std::runtime_error("short write");
}

#ifdef OZ_PEEL
#include "peel.cuh"
#endif

void lift_run(const std::vector<Event>& h,const std::vector<int>& ns,int stride) {
    const int streams=int(ns.size()), n=*std::max_element(ns.begin(),ns.end());
    // max ||a-b||^2 = 256*(255^2+31^2). The total mass therefore
    // grows by less than 2^25 per step. Every coordinate has magnitude
    // at most 2^23 times the mass. Each prime supplies over 30 bits.
    const int nc=2+(25*n+24+29)/30;
    std::vector<Channel> lanes{{0,0},{1162261467,15871423597ULL}};
    for(U p=2147483647;int(lanes.size())<nc;p-=2) {
        if(p<=(1U<<30)) throw std::runtime_error("insufficient channels");
        if(is_prime(p)) lanes.push_back({p,(~L(0))/p});
    }
    for(int s=0;s<streams;++s)
        for(int i=0;i<ns[s];++i)
            for(U v:h[s*stride+i].v) if(v>31) throw std::runtime_error("outside symbol alphabet");
    Buf<Event> data(h.size()); data.upload(h);
    Buf<Channel> channel(nc);channel.upload(lanes);
    Buf<int> count(streams);count.upload(ns);
    Buf<U> state(streams*nc*F);
    dim3 grid((nc+W-1)/W,streams);
    auto f=[&](){
        lattice<false><<<grid,W*32>>>(data.x,count.x,stride,channel.x,nc,state.x);
        CU(cudaGetLastError());
    };
    auto b=[&](){
        lattice<true><<<grid,W*32>>>(data.x,count.x,stride,channel.x,nc,state.x);
        CU(cudaGetLastError());
    };
    const long long forward=timing(f);
    std::vector<U> end(streams*nc*F);
    state.pull(end);
#ifdef OZ_PEEL
    peel_check(h,ns,stride,lanes,channel.x,state.x);
#endif
    const long long both=timing([&](){f();b();});
    std::vector<U> origin(end.size());
    state.pull(origin);
    for(size_t i=0;i<origin.size();++i)
        if(origin[i]!=U(i%F>=2*D)) throw std::runtime_error("lattice reverse mismatch");
    send_bytes(&streams,4);send_bytes(&nc,4);
    send_bytes(&forward,8);send_bytes(&both,8);
    for(const Channel& r:lanes) send_bytes(&r.p,4);
    send_bytes(end.data(),end.size()*sizeof(U));
}
