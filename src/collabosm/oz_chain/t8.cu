// Exact causal attention for HGC ternary addresses, one scalar value channel.
// Standalone research driver. Compile with nvcc -std=c++17 -O3 -arch=sm_89.
// The only floating values in the driver are CUDA event timings.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using I = long long;
using U = unsigned long long;
constexpr int L = 81, S = L*L, W = 3;
constexpr int shared_bytes = S * int(sizeof(I) + sizeof(int));
struct alignas(8) Item {
    uint8_t ql, qr, kl, kr;
    int8_t v, u;
    uint8_t pad[2];
};
struct alignas(16) Dual { I z, n; };

#define CU(x) do { cudaError_t err_ = (x); if (err_ != cudaSuccess) \
    throw std::runtime_error(cudaGetErrorString(err_)); } while (0)

__host__ __device__ int trit(int k, int i) {
    constexpr int m[] = {1,3,9,27};
    return k / m[i] % 3 - 1;
}
int rot(int key, int steps) {
    int a = trit(key,0), b = trit(key,1), c = trit(key,2), d = trit(key,3);
    for (int k = 0; k < (steps & 3); ++k) {
        int w = a, v = c;
        a = -b; b = w; c = -d; d = v;
    }
    return 40 + a + 3*b + 9*c + 27*d;
}
int weight(int q, int k, int mode) {
    int e = 0;
    for (int i = 0; i < 4; ++i)
        e += mode ? int(trit(q,i) == trit(k,i)) : 1 + trit(q,i)*trit(k,i);
    return 1 << e;
}
uint32_t next(uint32_t &x) {
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return x;
}

__device__ __forceinline__ Dual warp_sum(I z, I n) {
    #pragma unroll
    for (int delta=16; delta; delta>>=1) {
        z += __shfl_down_sync(0xffffffff, z, delta);
        n += __shfl_down_sync(0xffffffff, n, delta);
    }
    return {z,n};
}

// A checkpoint is represented before any spectral change of basis.
// Its maximum signed payload is 128 * 2^20, so two int32 fields suffice.
// A bounded number of checkpoints partitions the entire accepted path.
template<bool backward>
__global__ void histogram(const Item* events, int2* history, int length, int span) {
    const int root=blockIdx.y*length;
    const int first=blockIdx.x*span;
    const int last=min(length, first+span);
    int2* slice=history+(blockIdx.y*gridDim.x+blockIdx.x)*S;
    for(int i=first+threadIdx.x; i<last; i+=blockDim.x) {
        Item in=events[root+(backward ? length-1-i : i)];
        const int j=backward ? in.qr*L+in.ql : in.kr*L+in.kl;
        atomicAdd(&slice[j].x,1);
        atomicAdd(&slice[j].y,int(backward ? in.u : in.v));
    }
}

// Independent exclusive scans for the 6561 addresses. This loop runs
// over the bounded number of cuts, independent of the input length.
__global__ void prefix(int2* history, int parts) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=S) return;
    int a=0,b=0;
    int2* p=history+blockIdx.y*parts*S+j;
    for(int i=0; i<parts; ++i) {
        int2 old=p[i*S];
        p[i*S]=make_int2(a,b);
        a+=old.x;
        b+=old.y;
    }
}

template<class T> __device__ __forceinline__
void local(T* x, int i, int step, int phase) {
    T a=x[i],b=x[i+step],c=x[i+2*step];
    if (phase) {
        T z=a+b+c;
        x[i]=z+a; x[i+step]=z+b; x[i+2*step]=z+c;
    } else {
        T y=2*b;
        x[i]=4*a+y+c; x[i+step]=2*(a+b+c); x[i+2*step]=a+y+4*c;
    }
}

template<int step> __device__ __forceinline__
void axis(int* mass, I* num, int phase) {
    for(int i=threadIdx.x;i<S/3;i+=W*32) {
        const int j=i+(i/step)*(2*step);
        local(mass,j,step,phase);
        local(num,j,step,phase);
    }
    __syncthreads();
}

// Bank d owns {(x,y) : x+y = d mod 81}. For a column write and
// a row read every cell is served by its single owner, including
// the intersection. No cross-thread state fence inside the time loop.
template<bool backward>
__global__ void chain_scan(const Item* events, const uint16_t* table, Dual* part, int length, const int2* hist, int span, int phase) {
    extern __shared__ I memory[];
    I* num = memory;
    int* mass = reinterpret_cast<int*>(num+S);
    const int d = threadIdx.x;
    const int root = blockIdx.y * length;
    const int first = blockIdx.x * span, last = min(length, first+span);
    if(hist) {
        const int2* pre=hist+(blockIdx.y*gridDim.x+blockIdx.x)*S;
        for(int j=d; j<S; j+=W*32) {
            const int2 val=pre[j];
            mass[j]=val.x;
            num[j]=val.y;
        }
        __syncthreads();
        axis<1>(mass,num,phase);
        axis<3>(mass,num,phase);
        axis<9>(mass,num,phase);
        axis<27>(mass,num,phase);
    } else if(d < L) {
        #pragma unroll 1
        for (int x=0; x<L; ++x) {
            int y = d-x + (d<x ? L : 0);
            mass[x*L+y] = 0;
            num[x*L+y] = 0;
        }
    }
    #pragma unroll 1
    for (int i=first; i<last; ++i) {
        int t = root + (backward ? length-1-i : i);
        Item in = events[t];
        int a = backward ? in.ql : in.kl, b = backward ? in.qr : in.kr;
        int c = backward ? in.kl : in.ql, e = backward ? in.kr : in.qr;
        int v = backward ? in.u : in.v;
        I z = 0, n = 0;
        if (d < L) {
            const int x = d-b+(d<b ? L : 0);
            const int y = d-c+(d<c ? L : 0);
            // Keep q_left as the fast axis, matching the four transformed axes.
            const int j = b*L+x, k = y*L+c;
            const int w = table[a*L+x], r = table[e*L+y];
            mass[j] += w;
            num[j] += w*v;
            z = I(mass[k])*r;
            n = num[k]*r;
        }
        Dual add = warp_sum(z,n);
        if ((d & 31) == 0) part[(d>>5)*gridDim.y*length+t] = add;
    }
}

__global__ void finish(const Dual* part, Dual* result, int total) {
    const int t = blockIdx.x*blockDim.x+threadIdx.x;
    if (t >= total) return;
    Dual a=part[t], b=part[t+total], c=part[t+2*total];
    result[t]={a.z+b.z+c.z,a.n+b.n+c.n};
}

// Dense causal evaluation of the same kernel. One row per CTA.
// The operator is symmetric, the transpose traverses the opposite triangle.
template<bool backward>
__global__ void triangular(const Item* events, const uint16_t* table, Dual* result, int length) {
    const int i = blockIdx.x;
    const int t = blockIdx.y * length + i;
    Item q = events[t];
    const int a = backward ? q.kl : q.ql, b = backward ? q.kr : q.qr;
    I z=0, n=0;
    for (int r=threadIdx.x; r<(backward ? length-i : i+1); r+=blockDim.x) {
        Item k = events[backward ? t+r : t-r];
        const int c = backward ? k.ql : k.kl, d = backward ? k.qr : k.kr;
        const int w = int(table[a*L+c])*int(table[b*L+d]);
        z+=w;
        n+=w*(backward ? k.u : k.v);
    }
    Dual add = warp_sum(z,n);
    __shared__ Dual red[4];
    int lane = threadIdx.x & 31;
    if (lane == 0) red[threadIdx.x>>5] = add;
    __syncthreads();
    if (threadIdx.x < 32) {
        Dual p = lane < 4 ? red[lane] : Dual{0,0};
        Dual r = warp_sum(p.z,p.n);
        if (!lane) result[t] = r;
    }
}

template<bool backward>
void scan(const Item* in, const uint16_t* table, Dual* tmp, Dual* out, int b, int n,
          int2* hist, int parts, int phase) {
    const int span=(n+parts-1)/parts;
    if (parts>1) {
        CU(cudaMemsetAsync(hist,0,b*parts*S*sizeof(int2)));
        histogram<backward><<<dim3(parts,b),256>>>(in,hist,n,span);
        CU(cudaGetLastError());
        prefix<<<dim3((S+255)/256,b),256>>>(hist,parts);
        CU(cudaGetLastError());
    }
    chain_scan<backward><<<dim3(parts,b),32*W,shared_bytes>>>(in,table,tmp,n,parts>1?hist:nullptr,span,phase);
    CU(cudaGetLastError());
    finish<<<(b*n+255)/256,256>>>(tmp,out,b*n);
    CU(cudaGetLastError());
}

template<class Op> I median(Op op, int reps) {
    std::vector<I> times;
    cudaEvent_t a,b;
    CU(cudaEventCreate(&a));
    CU(cudaEventCreate(&b));
    op();
    CU(cudaDeviceSynchronize());
    for (int i=0; i<reps; ++i) {
        CU(cudaEventRecord(a));
        op();
        CU(cudaEventRecord(b));
        CU(cudaEventSynchronize(b));
        float ms = 0;
        CU(cudaEventElapsedTime(&ms,a,b));
        times.push_back(I(ms*1000000.0f+0.5f));
    }
    CU(cudaEventDestroy(a));
    CU(cudaEventDestroy(b));
    std::sort(times.begin(), times.end());
    return times[reps/2];
}

template<class T> struct Device {
    T* p{};
    explicit Device(size_t n) { CU(cudaMalloc(&p,n*sizeof(T))); }
    ~Device() { cudaFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void upload(const std::vector<T>& x) { CU(cudaMemcpy(p,x.data(),x.size()*sizeof(T),cudaMemcpyHostToDevice)); }
    void pull(std::vector<T>& x) { CU(cudaMemcpy(x.data(),p,x.size()*sizeof(T),cudaMemcpyDeviceToHost)); }
};

int run(int b, int n, int mode, int dense, int repeats, bool file, int parts) {
    const int size = b*n;
    std::vector<uint16_t> lut(S);
    for(int x=0; x<L; ++x)
        for(int y=0; y<L; ++y) lut[x*L+y] = uint16_t(weight(x,y,mode));
    std::vector<Item> h(size);
    uint32_t s=23051999;
    if (file) {
        if (std::fread(h.data(),sizeof(Item),size,stdin) != size || std::fgetc(stdin)!=EOF)
            throw std::runtime_error("bad canonical event extent");
        for (auto& r : h) {
            if (r.ql>=L || r.qr>=L || r.kl>=L || r.kr>=L || r.pad[0] || r.pad[1])
                throw std::runtime_error("bad canonical event");
        }
    } else {
        for (int seq=0; seq<b; ++seq) {
            int frame=0;
            for (int j=0; j<n; ++j) {
                frame=(frame+int(next(s)%4))%4;
                auto code = [&]() { return uint8_t(rot(int(next(s)%L),4-frame)); };
                auto val = [&]() { return int8_t(int(next(s)%255)-127); };
                h[seq*n+j] = Item{code(),code(),code(),code(),val(),val(),{0,0}};
            }
        }
    }
    int device=0;
    cudaDeviceProp prop{};
    CU(cudaGetDevice(&device));
    CU(cudaGetDeviceProperties(&prop,device));
    if (prop.sharedMemPerBlockOptin < shared_bytes)
        throw std::runtime_error("insufficient opt-in shared memory");
    CU(cudaFuncSetAttribute(chain_scan<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes));
    CU(cudaFuncSetAttribute(chain_scan<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes));
    Device<Item> in(size);
    Device<uint16_t> table(S);
    Device<Dual> tmp(3*size), out(size), oracle(size);
    Device<int2> hist(parts>1 ? S*b*parts : 1);
    in.upload(h);
    table.upload(lut);
    std::vector<Dual> got(size), ref(size);
    U signatures[2]={}, adj[2]={};
    I direct_ns[2]={}, scan_ns[2]={};
    size_t tested=0;
    for (int rev=0; rev<2; ++rev) {
        auto fast = [&](){
            if (rev) scan<true>(in.p,table.p,tmp.p,out.p,b,n,hist.p,parts,mode);
            else scan<false>(in.p,table.p,tmp.p,out.p,b,n,hist.p,parts,mode);
        };
        auto slow = [&](){
            if (rev) triangular<true><<<dim3(n,b),128>>>(in.p,table.p,oracle.p,n);
            else triangular<false><<<dim3(n,b),128>>>(in.p,table.p,oracle.p,n);
            CU(cudaGetLastError());
        };
        scan_ns[rev]=median(fast,repeats);
        out.pull(got);
        if (dense) {
            direct_ns[rev]=median(slow,repeats);
            oracle.pull(ref);
        }
        for (int i=0; i<size; ++i) {
            const int j = i%n;
            const I count = rev ? n-j : j+1;
            if (got[i].z<count || got[i].z>count*65536 || std::abs(got[i].n)>128*got[i].z)
                throw std::runtime_error("bound violation");
            adj[rev] += U(got[i].n)*U(rev ? h[i].v : h[i].u); // modulo 2^64
            signatures[rev] = (signatures[rev]^U(got[i].z))*1099511628211ULL;
            signatures[rev] = (signatures[rev]^U(got[i].n))*1099511628211ULL;
            if (!dense && j!=0 && j!=n/2 && j!=n-1) continue;
            if (!dense) {
                Dual v{0,0};
                const Item& q=h[i];
                for(int k=0; k<count; ++k) {
                    const Item& x=h[rev?i+k:i-k];
                    const int w=weight(rev?x.ql:q.ql,rev?q.kl:x.kl,mode)
                        *weight(rev?x.qr:q.qr,rev?q.kr:x.kr,mode);
                    v.z+=w;
                    v.n+=w*(rev?x.u:x.v);
                }
                ref[i]=v;
            }
            if (got[i].z!=ref[i].z || got[i].n!=ref[i].n) {
                std::fprintf(stderr, "direction=%d stream=%d time=%d\n",rev,i/n,i%n);
                throw std::runtime_error("dense replay mismatch");
            }
            ++tested;
        }
    }
    if (adj[0]!=adj[1]) throw std::runtime_error("transpose mismatch");
    std::printf("{\"device\":\"%s\",\"sm\":%d,\"mode\":\"%s\",\"source\":\"%s\","
                "\"streams\":%d,\"cuts_per_stream\":%d,\"cut_bytes_total\":%d,\"length\":%d,\"repetitions\":%d,\"resident_bytes_per_stream\":%d,"
                "\"dense\":%s,\"checked_forward_and_reverse_rows\":%zu,"
                "\"scan_ns\":[%lld,%lld],\"dense_ns\":[%lld,%lld],"
                "\"adjoint_mod64\":true,\"digest\":[\"%016llx\",\"%016llx\"]}\n",
                prop.name,10*prop.major+prop.minor,mode?"phase":"dot",file?"provided":"generated",
                b,parts,parts>1 ? b*parts*S*8 : 0,n,repeats,shared_bytes,dense?"true":"false",tested,
                scan_ns[0],scan_ns[1],direct_ns[0],direct_ns[1],signatures[0],signatures[1]);
    return 0;
}
} // namespace

int main(int argc,char** argv) {
    if (argc<6 || argc>8) {
        std::fprintf(stderr,"usage: t8 streams length phase dense odd_repetitions [stdin|generated] [parts]\n"); return 2;
    }
    try {
        int b=std::stoi(argv[1]), n=std::stoi(argv[2]), m=std::stoi(argv[3]);
        int d=std::stoi(argv[4]), r=std::stoi(argv[5]);
        int parts = argc==8 ? std::stoi(argv[7]) : 1;
        if(b<1 || b>512 || n<1 || n>1048576 || I(b)*n>(1<<23) ||
           (m!=0 && m!=1) || (d!=0 && d!=1) || r<1 || r>31 || !(r&1) ||
           (d && I(b)*n*n>(1LL<<33)) || parts<1 || parts>n || I(parts)*b>4096 ||
           (argc>=7 && std::string(argv[6])!="stdin" && std::string(argv[6])!="generated"))
            throw std::runtime_error("out-of-range probe");
        return run(b,n,m,d,r,argc>=7 && std::string(argv[6])=="stdin",parts);
    } catch(const std::exception& e) {
        std::fprintf(stderr,"t8: %s\n",e.what()); return 1;
    }
}
