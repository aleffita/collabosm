// Included inside oz_sample, after its graph-bound QSA capture kernel.
// Only an opt-in single-slot CLI graph may use this device-private scratch.
// There is no fitted multiplier and no selection or reranking of axes.
namespace fold {
#include "oz_transport_body.cuh"
#undef CU
__device__ Event events[512];
__device__ int count;
__device__ U context[512*D], result[M], endpoints[2][32*M];
__device__ int sealed[2];

__global__ void unpack() {
    const int j=captured-1;
    const int cell=blockIdx.x;
    const int axis=threadIdx.x;
    const int n=(j>=0 && j<32 && !invalid)?samples[j].n:0;
    if(!axis && !cell) count=n;
    if(cell>=n) return;
    const Cell& src=samples[j].rows[cell];
    // Signed K code and unsigned V code exactly as indexed by the native ABI.
    // Half scale and intercept fields are not operands of this path operator.
    const int t=axis%32;
    const auto v=src.v+24*(axis/32);
    events[cell].k[axis]=int8_t(src.k[34*(axis/32)+2+t]);
    events[cell].v[axis]=((v[8+t%16]>>(t>=16?4:0))&15)|(((v[4+t/8]>>(t%8))&1)<<4);
}

__global__ void seal(int ring) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (!count || i>=M) return;
    endpoints[ring][(captured-1)*M+i]=result[i];
    if (!i) ++sealed[ring];
}

// Device symbol names are not host-side device pointers. Resolve them on
// the owning CLI device when recording the graph, before passing arguments.
struct Buffers {
    Event* input{};
    int* size{};
    U *ctx{}, *matrix{};
    Buffers(){
        if (cudaGetSymbolAddress((void**)&input,events)!=cudaSuccess ||
            cudaGetSymbolAddress((void**)&size,count)!=cudaSuccess ||
            cudaGetSymbolAddress((void**)&ctx,context)!=cudaSuccess ||
            cudaGetSymbolAddress((void**)&matrix,result)!=cudaSuccess) {
            std::fprintf(stderr,"OZ_SAMPLE buffers unavailable\n");
            std::exit(1);
        }
    }
};
static void stage(cudaStream_t stream) {
    static const Buffers b;
    unpack<<<512,256,0,stream>>>();
    advance<Ring<0>,false><<<(H+W-1)/W,W*32,0,stream>>>(b.input,b.size,512,b.ctx,b.matrix);
    seal<<<(M+255)/256,256,0,stream>>>(0);
    advance<Ring<1162261467>,false><<<(H+W-1)/W,W*32,0,stream>>>(b.input,b.size,512,b.ctx,b.matrix);
    seal<<<(M+255)/256,256,0,stream>>>(1);
}

// Keep raw vectors in the CLI's memory. Report only aggregate checks.
// Serialize by row then column, matching the independent offline right replay.
static void report() {
    int n[2]={};
    if(cudaDeviceSynchronize()!=cudaSuccess ||
       cudaMemcpyFromSymbol(n,sealed,sizeof n)!=cudaSuccess) return;
    for(int r=0;r<2;++r){
        U matrix[M];
        std::vector<U> expected;
        std::vector<Event> chronological(512);
        uint64_t digest=0;
        if(n[r]!=32) return;
        for(int s=0;s<n[r];++s){
            if(cudaMemcpyFromSymbol(matrix,endpoints,sizeof matrix,(r*32+s)*sizeof matrix)!=cudaSuccess) return;
            Record row;
            if(cudaMemcpyFromSymbol(&row,samples,sizeof row,s*sizeof row)!=cudaSuccess) return;
            if (row.n<1 || row.n>512) return;
            for(int t=0;t<row.n;++t) {
                auto& e=chronological[t];
                for(int j=0;j<8;++j){
                    const auto k=row.rows[t].k+34*j;
                    const auto v=row.rows[t].v+24*j;
                    uint32_t hi=0;
                    for(int b=0;b<4;++b) hi|=uint32_t(v[4+b])<<(8*b);
                    for(int i=0;i<32;++i){
                        e.k[32*j+i]=int8_t(k[2+i]);
                        e.v[32*j+i]=((v[8+(i&15)]>>((i>>4)*4))&15)|(((hi>>i)&1)<<4);
                    }
                }
            }
            if (r) right_replay<Ring<1162261467>>(chronological.data(),row.n,expected);
            else right_replay<Ring<0>>(chronological.data(),row.n,expected);
            for(int a=0;a<H;++a) for(int b=0;b<H;++b){
                if (expected[a*H+b]!=matrix[b*H+a]){
                    std::fprintf(stderr,"OZ_SAMPLE matrix mismatch\n");
                    return;
                }
                digest=(digest^matrix[b*H+a])*1099511628211ULL;
            }
        }
        std::fprintf(stderr,"OZ_ENDPOINT_VERIFIED %d %d %016llx\n",r,n[r],(unsigned long long)digest);
    }
}
} // namespace fold
