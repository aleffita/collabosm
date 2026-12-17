// Included in the private namespace of transport.cu with OZ_RECOVER.
// Observer sees the change of the last row and one adaptively chosen
// column of each accepted operator. Recovery never reads the input events.
// The column is a chart witness, not a statically preferred coordinate.

template<class R> __host__ __device__ inline int valuation(U x) {
    if constexpr(R::p==0) {
        if(!x) return 32;
#ifdef __CUDA_ARCH__
        return __ffs(int(x))-1;
#else
        return __builtin_ctz(x);
#endif
    } else {
        if(!x) return 19;
        int r=0;
        while(x%3==0){++r;x/=3;}
        return r;
    }
}

struct Pivot {
    int col, order;
};

template<class R, bool second>
__global__ void observe_steps(const Event* data,const int* ns,int stride,U* last,
                              const Pivot* pivots,U* column) {
    const int lane=threadIdx.x%32, s=blockIdx.y;
    const int c=blockIdx.x*W+threadIdx.x/32;
    if(c>=H) return;
    U x[8];
    #pragma unroll
    for(int i=0;i<8;++i) x[i]=U(i*32+lane==c);
    U m=U(c==D);
    for(int i=0;i<ns[s];++i) {
        const int t=s*stride+i;
        const Event& e=data[t];
        U sum=0, v[8];
        #pragma unroll
        for(int j=0;j<8;++j) {
            const int a=32*j+lane;
            v[j]=e.v[a];
            U z=R::add(x[j],R::neg(R::mul(m,v[j])));
            sum=R::mac(sum,R::put(e.k[a]),z);
        }
        U r=reduce<R>(sum);
        bool pick=false;
        if constexpr(second) pick=(pivots[t].col==c);
        #pragma unroll
        for(int j=0;j<8;++j) {
            U old=x[j];
            x[j]=R::mac(old,r,v[j]);
            if(pick) column[t*D+32*j+lane]=R::add(x[j],R::neg(old));
        }
        U old=m;
        m=R::add(m,r);
        if constexpr(!second) if(!lane) last[t*H+c]=R::add(m,R::neg(old));
    }
}

template<class R> __global__ void select_chart(const U* last, const int* ns, int stride, Pivot* pivots) {
    int t=blockIdx.x+stride*blockIdx.y;
    if(blockIdx.x>=ns[blockIdx.y]) return;
    int i=threadIdx.x;
    __shared__ int score[D];
    int a=valuation<R>(last[t*H+i])*512+i;
    if(i==0) a=min(a,valuation<R>(last[t*H+D])*512+D);
    score[i]=a;
    __syncthreads();
    for(int j=128;j;j/=2) {
        if(i<j) score[i]=min(score[i],score[i+j]);
        __syncthreads();
    }
    if(!i) pivots[t]={score[0]%512,score[0]/512};
}

// One CTA owns one chain. C maintains the inverse of the previous
// accepted product. rho is its observed last-row increment.
// w = rho C. Update C <- C - (C u) w using the recovered v and w.
template<class R> __global__ void recover_events(
    const int* ns,int stride,const U* last,const Pivot* pivots,const U* column,
    U* weights,uint8_t* values,U* inverses,int* invalid
) {
    int s=blockIdx.x, d=threadIdx.x, lane=d%32;
    U* C=inverses+s*M;
    __shared__ U rho[H],w[H],v[H],p[H];
    for(int j=d;j<M;j+=D) C[j]=U(j%(H+1)==0);
    __syncthreads();
    for(int i=0;i<ns[s];++i) {
        int t=s*stride+i;
        Pivot pv=pivots[t];
        rho[d]=last[t*H+d];
        if(!d) { rho[D]=last[t*H+D];v[D]=1; }
        U a=last[t*H+pv.col], b=column[t*D+d];
        int hits=0;
        U value=0, candidate=0;
        #pragma unroll
        for(int k=0;k<32;++k) {
            if(candidate==b){ value=k; ++hits; }
            candidate=R::add(candidate,a);
        }
        if(hits!=1) {
            if(a||b) atomicAdd(invalid,1);
            value=0; // null write has a canonical representative
        }
        values[t*D+d]=uint8_t(value);
        v[d]=value;
        __syncthreads();
        for(int j=d;j<H;j+=D) {
            U acc=0;
            #pragma unroll 4
            for(int k=0;k<H;++k) acc=R::mac(acc,rho[k],C[k*H+j]);
            weights[t*H+j]=acc;
            w[j]=acc;
        }
        // C u from the same generation of C.
        for(int row=d/32;row<H;row+=8) {
            U acc=0;
            #pragma unroll
            for(int k=lane;k<D;k+=32) acc=R::mac(acc,C[row*H+k],v[k]);
            U sum=reduce<R>(acc);
            if(!lane) p[row]=R::add(sum,C[row*H+D]);
        }
        __syncthreads();
        for(int j=d;j<M;j+=D) C[j]=R::add(C[j],R::neg(R::mul(p[j/H],w[j%H])));
        __syncthreads();
    }
}

template<class R> void recover_test(const std::vector<Event>& h,const std::vector<int>& counts,
                                    int stride,const Event* data,const int* ns) {
    const int streams=counts.size(), size=streams*stride;
    Buf<U> last(size*H),column(size*D),weights(size*H),inverse(streams*M);
    Buf<uint8_t> values(size*D);
    Buf<Pivot> pivots(size);
    Buf<int> invalid(1);
    dim3 grid((H+W-1)/W,streams);
    // Public observation stage, including the second pass to avoid retaining
    // every 257x257 matrix in the trajectory.
    auto observe_state=[&](){
        observe_steps<R,false><<<grid,W*32>>>(data,ns,stride,last.x,nullptr,nullptr);
        CU(cudaGetLastError());
        select_chart<R><<<dim3(stride,streams),D>>>(last.x,ns,stride,pivots.x);
        CU(cudaGetLastError());
        observe_steps<R,true><<<grid,W*32>>>(data,ns,stride,nullptr,pivots.x,column.x);
        CU(cudaGetLastError());
    };
    auto backward=[&](){
        CU(cudaMemsetAsync(invalid.x,0,sizeof(int)));
        recover_events<R><<<streams,D>>>(ns,stride,last.x,pivots.x,column.x,
                                          weights.x,values.x,inverse.x,invalid.x);
        CU(cudaGetLastError());
    };
    const auto collect=timing(observe_state), back=timing(backward);
    std::vector<Pivot> picked(size);
    std::vector<U> recovered(size*H);
    std::vector<uint8_t> v(size*D);
    std::vector<int> bad(1);
    pivots.pull(picked);weights.pull(recovered);values.pull(v);invalid.pull(bad);
    if(bad[0]) throw std::runtime_error("ambiguous non-null column");
    size_t n=0,zero=0,moved=0,fail=0;
    int peak=0, hist[33]={};
    for(int s=0;s<streams;++s) for(int j=0;j<counts[s];++j) {
        ++n;
        const int t=s*stride+j;
        const Event& e=h[t];
        bool null=true; int order=R::p?19:32, d=0;
        for(int i=0;i<D;++i) {
            null&=!e.k[i];
            d-=int(e.k[i])*int(e.v[i]);
            order=std::min(order,valuation<R>(R::put(e.k[i])));
            fail+=(recovered[t*H+i]!=R::put(e.k[i]));
        }
        fail+=recovered[t*H+D]!=R::put(d);
        if(order!=picked[t].order) throw std::runtime_error("lost local ideal");
        ++hist[order];
        moved+=picked[t].col!=0;
        if(null) {++zero; continue;}
        peak=std::max(order,peak);
        for(int i=0;i<D;++i) fail+=v[t*D+i]!=e.v[i];
    }
    if(fail) throw std::runtime_error("recovered event differs");
    std::printf("{\"operator\":\"state_observation\",\"modulus\":%llu,\"events\":%zu,"
        "\"null_events\":%zu,\"switched_witness\":%zu,\"key_symbols\":%zu,"
        "\"identified_value_symbols\":%zu,\"max_nonzero_order\":%d,\"valuation_counts\":{",
        R::p?static_cast<unsigned long long>(R::p):4294967296ULL,
        n,zero,moved,n*D,(n-zero)*D,peak);
    int k=0;
    for(int i=0;i<=32;++i) if(hist[i])
        std::printf("%s\"%d\":%d",k++?",":"",i,hist[i]);
    std::printf("},\"mismatches\":0,\"observation_ns\":%lld,\"inverse_ns\":%lld,"
                "\"median_repeats\":7}\n",collect,back);
}
