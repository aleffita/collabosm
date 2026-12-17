// Balanced mixed-radix conversion and endpoint-only inverse. All work
// below, including the quotient decisions, is integer. No original
// events, intermediate states, per-stream lengths or selectors are
// arguments of either device kernel.
constexpr int Pitch=544, MaxWords=416;
using Wide = long long;

// Write the unique balanced representative sum_i digit_i prod_{j<i} p_j.
// The first two independent controls are omitted. For each odd p_i the
// digit lies in [-(p_i-1)/2,(p_i-1)/2], hence the total lies in the
// centered fundamental domain. Work modulo 2^(32*words) after centering.
__global__ void centered_words(const U* state,const Channel* lanes,int nc,const U* inverses,
                               const U* base,int length,U* result) {
    const int s=blockIdx.y, j=blockIdx.x, i=threadIdx.x, n=nc-2;
    __shared__ I digits[512];
    __shared__ Wide lo[MaxWords],hi[MaxWords];
    Channel p={0,0};
    U v=0;
    if(i<n) {
        p=lanes[i+2];
        v=state[(s*nc+i+2)*F+j];
    }
    for(int a=0;a<n;++a){
        if(i==a) digits[a]=v>p.p/2 ? I(v)-I(p.p) : I(v);
        __syncthreads();
        if(i>a && i<n) v=p.apply((Wide(v)-digits[a])*inverses[a*n+i]);
    }
    if(i<length) {
        Wide l=0,h=0;
        for(int a=0;a<n;++a) {
            Wide product=Wide(digits[a])*base[a*length+i];
            l+=U(product);
            h+=product>>32;
        }
        lo[i]=l; hi[i]=h;
    }
    __syncthreads();
    if(i==0) {
        Wide carry=0;
        for(int k=0;k<length;++k) {
            carry+=lo[k];
            result[(s*length+k)*Pitch+j]=U(carry);
            carry=(carry>>32)+hi[k];
        }
    }
}

// floor(value/2^shift). The quotient is known to fit a signed word
// because every coordinate is bounded by 128 times the current mass.
__device__ __forceinline__ I leading(const U* x,int stride,int len,int shift){
    const int a=shift>>5,b=shift&31;
    U lo=x[a*stride],hi=(a+1<len)?x[(a+1)*stride]:U(I(lo)>>31);
    return I(b ? (lo>>b)|(hi<<(32-b)) : lo);
}

__device__ __forceinline__ bool decide_wall(const U* x,const U* mass,int len,I c) {
    Wide carry=0;
    for(int k=0;k<len-1;++k)
        carry=(carry+2*Wide(x[k*Pitch])-Wide(c)*mass[k])>>32;
    return carry+2*Wide(I(x[(len-1)*Pitch]))-Wide(c)*mass[len-1]>=0;
}

// A strict comparison to the wall a-1/2 is sufficient. A pair of
// leading slices gives a certified enclosure of radius 2+|c|.
// Only an enclosure touching the wall needs the lower limbs.
__device__ __forceinline__ I last_integer(
    const U* x,const U* mass,int len,int shift,I m,U* refined) {
    const I q=leading(x,Pitch,len,shift);
    I a=-128;
    #pragma unroll 1
    for(int b=128;b;b>>=1) {
        I t=a+b,c=2*t-1;
        I margin=2*q-c*m;
        bool ge=margin>0;
        if(margin<=257 && margin>=-257) {
            ge=decide_wall(x,mass,len,c);
            atomicAdd(refined,1U);
        }
        if(ge) a=t;
    }
    return a;
}

// One owner per path. The sole stopping rule is return to the seed.
// capacity bounds the output allocation, independently of the actual
// history. Recovered symbols have chronological order reversed.
__global__ void peel_endpoint(U* result,int length,int capacity,Event* answers,
                              int* depth,U* refined) {
    const int s=blockIdx.x,j=threadIdx.x,lane=j%32,warp=j/32;
    U* p=result+s*length*Pitch;
    __shared__ U mass[MaxWords],z[MaxWords];
    __shared__ Wide acc[MaxWords];
    __shared__ I site[2*D],part[16];
    __shared__ int len,shift,m,norm;
    int t=0;
    if(!j) len=length;
    __syncthreads();
    for(;;) {
        int prior=len;
        if(j<prior) mass[j]=p[j*Pitch+2*D+1];
        __syncthreads();
        if(!j) {
            int h=prior-1;
            while(h>0 && !mass[h]) --h;
            len=min(length,h+2);
            if(h==0 && mass[0]<=1) len=(mass[0]==1?0:-1);
            if(len>0){
                shift=max(0,32*h+31-__clz(mass[h])-14);
                m=leading(mass,1,len,shift);
            }
        }
        __syncthreads();
        if(len<=0) {
            if(!j) depth[s]=len==0 ? t : -1;
            // Verify all significant limbs of the terminal point.
            int valid=1;
            for(int d=j;d<F;d+=2*D) {
                for(int k=0;k<prior;++k)
                    if(p[k*Pitch+d]!=U(k==0 && d>=2*D)) valid=0;
            }
            if(!__syncthreads_and(valid) && !j) depth[s]=-2;
            return;
        }
        if(t==capacity){if(!j) depth[s]=-3;return;}
        I a=last_integer(p+j,mass,len,shift,m,refined);
        site[j]=a;
        if(j<D) answers[s*capacity+t].k[j]=int8_t(a);
        else answers[s*capacity+t].v[j-D]=uint8_t(a);
        I q=a*a;
        #pragma unroll
        for(int b=16;b;b/=2) q+=__shfl_xor_sync(0xffffffff,q,b);
        if(!lane) part[warp]=q;
        __syncthreads();
        if(!j){
            I total=0;
            #pragma unroll
            for(int i=0;i<16;++i) total+=part[i];
            norm=total;
        }
        __syncthreads();
        // Recompute the exact, stationary height at the selected site.
        for(int k=warp;k<len;k+=16) {
            Wide dot=0;
            #pragma unroll
            for(int i=lane;i<2*D;i+=32) dot+=Wide(site[i])*p[k*Pitch+i];
            #pragma unroll
            for(int b=16;b;b/=2) dot+=__shfl_xor_sync(0xffffffff,dot,b);
            if(!lane) acc[k]=p[k*Pitch+2*D]-2*dot+Wide(norm)*mass[k];
        }
        __syncthreads();
        if(!j) {
            Wide carry=0;
            for(int k=0;k<len;++k) {
                carry+=acc[k]; z[k]=U(carry); carry>>=32;
            }
        }
        __syncthreads();
        for(int d=j;d<F;d+=2*D) {
            const I c=d<2*D ? site[d] : (d==2*D ? norm : 1);
            Wide carry=0;
            for(int k=0;k<len;++k) {
                carry+=Wide(p[k*Pitch+d])-Wide(c)*z[k];
                p[k*Pitch+d]=U(carry);
                carry>>=32;
            }
        }
        ++t;
        __syncthreads();
    }
}

U inverse_mod(U a,U p) {
    L x=a%p,y=1;
    for(U n=p-2;n;n>>=1) {
        if(n&1) y=y*x%p;
        x=x*x%p;
    }
    if(y*a%p!=1) throw std::runtime_error("bad channel inverse");
    return U(y);
}

void peel_check(const std::vector<Event>& h,const std::vector<int>& ns,int capacity,
                const std::vector<Channel>& lanes,const Channel* device,const U* state) {
    int streams=int(ns.size()),nc=int(lanes.size()),n=nc-2;
    // Derive the allocated height from public coverage alone.
    int length=(30*n+31)/32;
    if(length>MaxWords || n>512) throw std::runtime_error("unsupported coverage");
    std::vector<U> inv(n*n,0),base(n*length,0);
    base[0]=1;
    for(int a=0;a<n;++a){
        for(int i=a+1;i<n;++i)
            inv[a*n+i]=inverse_mod(lanes[a+2].p,lanes[i+2].p);
        if(a+1==n) break;
        L carry=0;
        for(int i=0;i<length;++i){
            carry+=L(base[a*length+i])*lanes[a+2].p;
            base[(a+1)*length+i]=U(carry);
            carry>>=32;
        }
    }
    Buf<U> iv(n*n),weights(n*length),limbs(streams*length*Pitch),extra(1);
    Buf<Event> recovered(streams*capacity);
    Buf<int> depth(streams);
    iv.upload(inv); weights.upload(base);
    auto canon=[&](){
        centered_words<<<dim3(F,streams),512>>>(state,device,nc,iv.x,weights.x,length,limbs.x);
        CU(cudaGetLastError());
    };
    auto peel=[&](){
        CU(cudaMemsetAsync(extra.x,0,sizeof(U)));
        peel_endpoint<<<streams,512>>>(limbs.x,length,capacity,recovered.x,depth.x,extra.x);
        CU(cudaGetLastError());
    };
    const long long join_ns=timing(canon);
    const long long all_ns=timing([&](){canon();peel();});
    std::vector<Event> answers(streams*capacity);
    std::vector<int> depths(streams);
    std::vector<U> slow(1);
    depth.pull(depths);recovered.pull(answers);extra.pull(slow);
    int total=0;
    for(int s=0;s<streams;++s) {
        if(depths[s]!=ns[s]) {
            std::fprintf(stderr,"window %d found depth %d expected %d\n",s,depths[s],ns[s]);
            throw std::runtime_error("failed terminal check");
        }
        total+=depths[s];
        for(int t=0;t<depths[s];++t){
            const Event& got=answers[s*capacity+t];
            const Event& expected=h[s*capacity+depths[s]-1-t];
            for(int j=0;j<D;++j)
                if(got.v[j]!=expected.v[j] || got.k[j]!=expected.k[j])
                    throw std::runtime_error("endpoint-only mismatch");
        }
    }
    std::fprintf(stderr,"{\"endpoint_inverse_gpu\":{\"windows\":%d,\"events\":%d,"
        "\"discovered_depths\":%d,\"compared_symbols\":%d,\"source_reads\":0,"
        "\"mismatches\":0,\"refined_walls\":%u,\"allocated_words\":%d,"
        "\"join_ns\":%lld,\"join_and_peel_ns\":%lld,\"median_repeats\":7}}\n",
        streams,total,streams,total*2*D,slow[0],length,join_ns,all_ns);
}
