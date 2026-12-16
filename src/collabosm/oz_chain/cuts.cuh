// Included inside the private namespace of transport.cu.
// Boundary preparation and exact rank-two replacement on an accepted path.
// No path is recomputed by the hot arm. All columns are compared.

template<class R> __global__ void factors(
    const Event* data, const Event* changed, int stride, int pivot,
    const U* left, const U* right, U* vectors
) {
    const int lane=threadIdx.x&31, s=blockIdx.y;
    const int j=blockIdx.x*W+threadIdx.x/32;
    if(j>=H) return;
    const Event& e=data[s*stride+pivot];
    const Event& f=changed[s*stride+pivot];
    const U* col=left+s*M+j*H;
    const U* row=right+s*M+j;
    U a=0,b=0,c=0,d=0;
    #pragma unroll
    for(int i=0;i<8;++i) {
        int k=lane+i*32;
        U l=col[k], r=row[k*H];
        a=R::mac(a,r,U(e.v[k]));
        b=R::mac(b,r,U(f.v[k]));
        c=R::mac(c,R::put(e.k[k]),R::add(l,R::neg(R::mul(col[D],U(e.v[k])))));
        d=R::mac(d,R::put(f.k[k]),R::add(l,R::neg(R::mul(col[D],U(f.v[k])))));
    }
    a=R::add(reduce<R>(a),row[D*H]);
    b=R::add(reduce<R>(b),row[D*H]);
    c=reduce<R>(c);
    d=reduce<R>(d);
    if(!lane) {
        U* v=vectors+s*4*H+j;
        v[0]=a;v[H]=b;v[2*H]=c;v[3*H]=d;
    }
}

template<class R> __global__ void repair(const U* endpoint, const U* vectors, U* patched) {
    const int s=blockIdx.y, j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=M) return;
    const U* v=vectors+s*(4*H);
    const int row=j%H, col=j/H;
    U old=R::mul(v[row],v[2*H+col]);
    U fresh=R::mul(v[H+row],v[3*H+col]);
    patched[s*M+j]=R::add(endpoint[s*M+j],R::add(fresh,R::neg(old)));
}

// Change affine charts p -> (permutation p.x + b p.m, p.m).
// An odd multiplier gives a permutation over 256 coordinates.
__host__ inline int perm(int i,int s) {return (i*73+29+s*5)&255;}
__host__ inline U shift(int i,int s) {return U((i*37+s*11+3)&31);}

template<class R> void cuts(
    const std::vector<Event>& input,const std::vector<int>& counts,int stride,
    const Event* data,const int* ns,U* ctx,const std::vector<U>& endpoint
) {
    const int streams=counts.size(), size=streams*stride;
    const int pivot=*std::min_element(counts.begin(),counts.end())/2;
    std::vector<int> l(streams,pivot),r(counts);
    std::vector<Event> modified=input,frame(input);
    for(int s=0;s<streams;++s) {
        r[s]-=pivot+1;
        Event& e=modified[s*stride+pivot];
        int c=(s*31)&255;
        e.k[c]=e.k[c]==127?126:e.k[c]+1;
        e.v[(c+37)&255]^=1;
        for(int i=0;i<counts[s];++i) {
            int t=s*stride+i;
            for(int j=0;j<D;++j) {
                frame[t].v[j]=uint8_t(input[t].v[perm(j,s)]+shift(j,s));
                frame[t].k[j]=input[t].k[perm(j,s)];
            }
        }
    }
    Buf<Event> alt(size);
    alt.upload(modified);
    Buf<int> nl(streams),nr(streams);nl.upload(l);nr.upload(r);
    Buf<U> a(streams*M),b(streams*M),old(streams*M),vectors(streams*4*H),
        patch(streams*M),expected(streams*M);
    old.upload(endpoint);
    dim3 grid((H+W-1)/W,streams);
    auto fold=[&](const Event* in,const int* n,U* dst) {
        advance<R,false><<<grid,W*32>>>(in,n,stride,ctx,dst);
        CU(cudaGetLastError());
    };
    auto establish=[&](){
        fold(data,nl.x,a.x);
        fold(data+pivot+1,nr.x,b.x);
    };
    auto hot=[&](){
        factors<R><<<grid,W*32>>>(data,alt.x,stride,pivot,a.x,b.x,vectors.x);
        CU(cudaGetLastError());
        repair<R><<<dim3((M+255)/256,streams),256>>>(old.x,vectors.x,patch.x);
        CU(cudaGetLastError());
    };
    const auto prep=timing(establish), update=timing(hot);
    const auto replay=timing([&](){fold(alt.x,ns,expected.x);});
    std::vector<U> x(streams*M),y(streams*M);
    patch.pull(x);
    expected.pull(y);
    size_t edits=0;
    for(size_t j=0;j<x.size();++j) {
        if(x[j]!=y[j]) throw std::runtime_error("rank-two replay disagrees");
        edits+=(x[j]!=endpoint[j]);
    }
    alt.upload(frame);
    fold(alt.x,ns,expected.x);
    expected.pull(y);
    // Compare P' G = G P, including the translational column.
    for(int s=0;s<streams;++s) {
        const U* p=endpoint.data()+s*M;
        const U* q=y.data()+s*M;
        for(int i=0;i<H;++i) for(int j=0;j<H;++j) {
            const int dest=j<D?perm(j,s):D;
            U lhs=q[j*H+i];
            if(j==D) {
                for(int k=0;k<D;++k) lhs=R::mac(lhs,q[k*H+i],shift(k,s));
            }
            U rhs=i==D?p[dest*H+D]:R::mac(p[dest*H+perm(i,s)],shift(i,s),p[dest*H+D]);
            if(lhs!=rhs) throw std::runtime_error("affine chart mismatch");
        }
    }
    std::printf("{\"operator\":\"incidence_repair\",\"modulus\":%llu,\"windows\":%d,"
                "\"pivot\":%d,\"changed_entries\":%zu,\"entries\":%zu,\"frames_match\":true,"
                "\"boundary_ns\":%lld,\"repair_ns\":%lld,\"replay_ns\":%lld,"
                "\"endpoint_and_cuts_bytes\":%zu,\"median_repeats\":7}\n",
                R::p?static_cast<unsigned long long>(R::p):4294967296ULL,
                streams,pivot,edits,x.size(),prep,update,replay,size_t(3)*streams*M*sizeof(U));
}
