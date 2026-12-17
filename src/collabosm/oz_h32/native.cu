// Linux SM89 opt-in CLI intervention. One immutable Mix33G host expert per
// verify window, after the placements are final. The caller owns its output.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "hot.cu"
#include "matrix.cu"

extern "C" int oz_grid(const int64_t*, int, int, int8_t*, int64_t*);

namespace oz_native {
using I = int64_t;
using U = uint64_t;
using Wide = unsigned __int128;
constexpr int raw_bytes=1900544;
constexpr int weights=1<<20, tiles=weights/128, quarters=weights/32;
constexpr int count=16;

static void check(cudaError_t e) {
    if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

static I half(const uint8_t* p) {
    const int bits=p[0]+256*p[1], e=(bits>>10)&31;
    if (e==31) throw std::overflow_error("nonfinite scale");
    const I m=(bits&1023)+(e?1024:0);
    return (bits>>15 ? -m:m)*(I(1)<<std::max(0,e-1));
}

static bool input(const void* raw,int8_t* q,int& shift) {
    uint32_t bits[2048];
    std::memcpy(bits,raw,sizeof bits);
    shift=30;
    for(auto b:bits) shift=std::min(shift,133-int((b>>23)&255));
    if(shift<0) return false;
    for (int i=0;i<2048;++i) {
        uint32_t b=bits[i];
        int e=(b>>23)&255;
        int m=(b&0x7fffff)+(e?1<<23:0);
        int r=std::min(31,150-std::max(1,e)-shift);
        int a=m>>r, rem=m-(a<<r), h=1<<(r-1);
        a+=rem>h || (rem==h && (a&1));
        q[i]=int8_t(b>>31 ? -a : std::min(127,a));
    }
    return true;
}

static uint32_t wire(I numerator,U unit) {
    if(!numerator) return 0;
    const unsigned sign=numerator<0 ? 0x80000000u : 0;
    Wide n=Wide(numerator<0 ? -numerator:numerator)*unit;
    Wide d=Wide(4160)<<48;
    // Nonzero outputs here are normal: numerator >=1, denominator <2^61.
    int e=0;
    while(n<d){ n<<=1; --e; }
    while(n>=2*d){ d<<=1; ++e; }
    // d is a multiple of 2^48. Scale the denominator exactly instead of
    // risking a 128-bit overflow for the largest valid n * unit.
    d>>=23;
    Wide r=n%d, q=n/d;
    q+=2*r>d || (2*r==d && (q&1));
    return sign|(uint32_t(e+126)<<23)+uint32_t(q);
}

// Cold Q4_K gate/up and Q5_K down. Decode the half scale bits in units
// of 2^-24, exact unsigned levels and integer minima. No FP conversion.
static bool lower(const uint8_t* raw,int width,bool fit,std::vector<int8_t>& ordered,std::vector<I>& gains) {
    bool five=width==512;
    std::vector<I> u(weights),peaks(tiles);
    std::vector<int8_t> q(weights);
    for(int block=0;block<4096;++block) {
        auto p=raw+block*(five?176:144);
        I d=half(p),minimum=half(p+2);
        auto b=p+4, bytes=p+(five?48:16);
        for(int t=0;t<8;++t) {
            int j=t%4;
            I scale=t<4 ? b[j]&63 : (b[8+j]&15)+16*(b[j]>>6);
            I bias=t<4 ? b[4+j]&63 : (b[8+j]>>4)+16*(b[4+j]>>6);
            auto v=u.data()+block*256+32*t;
            for(int i=0;i<32;++i) {
                int code=(bytes[(t/2)*32+i]>>(4*(t%2)))&15;
                if(five) code+=16*((p[16+i]>>t)&1);
                v[i]=code*scale*d-bias*minimum;
            }
            for(int h=1;h<32;h*=2)
                for(int a=0;a<32;a+=2*h)
                    for(int i=a;i<a+h;++i) {
                        I x=v[i],y=v[i+h];
                        v[i]=x+y; v[i+h]=x-y;
                    }
        }
    }
    if(fit) {
        if(oz_grid(u.data(),tiles,13,q.data(),peaks.data())) return false;
    } else for(int b=0;b<tiles;++b) {
        I peak=0;
        for(int i=128*b;i<128*b+128;++i) peak=std::max(peak,std::abs(u[i]));
        peaks[b]=peak;
        I den=std::max<I>(1,9*peak);
        for(int i=128*b;i<128*b+128;++i) {
            I n=130*std::abs(u[i]);
            I a=n/den, r=n%den;
            a+=2*r>den || (2*r==den && (a&1));
            q[i]=int8_t((u[i]<0?-1:1)*std::min<I>(13,a));
        }
    }
    int height=weights/width;
    ordered.resize(weights);
    gains.resize(tiles);
    for(int i=0;i<tiles;++i) {
        if(peaks[i]<0 || peaks[i]>INT64_MAX/(9LL*(width/32)*265408)) return false;
        gains[(i%(width/128))*height+i/(width/128)]=peaks[i];
    }
    for(int i=0;i<quarters;++i) {
        int pos=(i%(width/32))*height+i/(width/32);
        std::memcpy(ordered.data()+pos*32,q.data()+32*i,32);
    }
    return true;
}

// One owner per process and device, protected by a mutex. Stream completion
// fences every reader before mutation. No cudaMalloc in the hot path.
struct Matrix {
    int* cache;
    long long* gains;
};

struct Entry {
    int id=-1;
    U serial=0;
    std::vector<uint8_t> bytes;
    Matrix m[3];
};

struct Context {
    cudaStream_t stream{};
    int device=-1;
    Entry entries[count];
    U serial=0;
    int8_t* w;
    uint8_t* tags;
    int* a;
    int* b;
    long long *scales,*g,*u,*result,*unit;
    int* reject;

    template<class T> void alloc(T*& p,size_t n) {
        check(cudaMallocAsync((void**)&p,n*sizeof(T),stream));
    }
    template<class A,class B> void put(A* p,const B* data,size_t n) {
        check(cudaMemcpyAsync(p,data,n,cudaMemcpyHostToDevice,stream));
    }
    Context() {
        check(cudaGetDevice(&device));
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        alloc(w,weights); alloc(tags,quarters/2);
        alloc(a,512); alloc(b,128); alloc(scales,64); alloc(g,512); alloc(u,512);
        alloc(result,2048); alloc(unit,1); alloc(reject,1);
        for (auto& e:entries) for(auto& m:e.m) {
            alloc(m.cache,weights/4);
            alloc(m.gains,tiles);
        }
        long long ones[64];
        std::fill(ones,ones+64,1);
        put(scales,ones,sizeof ones);
        sync();
    }
    void sync(){
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
    }
    bool stage(Entry& e,const uint8_t* blob,int id,bool fit) {
        e.id=-1;
        std::vector<int8_t> ordered;
        std::vector<I> gains;
        for(int i=0;i<3;++i) {
            auto& m=e.m[i];
            if(!lower(blob+i*144*4096,i==2 ? 512:2048,fit,ordered,gains)) return false;
            put(w,ordered.data(),weights);
            put(m.gains,gains.data(),tiles*sizeof(I));
            prepare_offset<<<quarters/4,128,0,stream>>>(w,m.cache,tags,quarters);
            embed<<<quarters/128,128,0,stream>>>(m.cache,tags,quarters);
            sync();
        }
        e.bytes.assign(blob,blob+raw_bytes);
        e.id=id;
        return true;
    }
    void apply(const Matrix& m,int width,const int* x,long long* y){
        int height=weights/width;
        project_embedded<<<height/128,128,0,stream>>>(m.cache,m.gains,x,scales,y,height,width/32);
    }
    bool run(int id,const uint8_t* blob,const void* x,void* out,bool fit,bool& hit) {
        int8_t q[2048]; int shift;
        if(!input(x,q,shift)) return false;
        Entry* candidate=entries;
        for(auto& e:entries){
            if(e.id==id && !std::memcmp(blob,e.bytes.data(),raw_bytes)){
                candidate=&e; hit=true; break;
            }
            if(e.serial<candidate->serial) candidate=&e;
        }
        if(!hit && !stage(*candidate,blob,id,fit)) return false;
        candidate->serial=++serial;
        put(a,q,sizeof q);
        check(cudaMemsetAsync(reject,0,sizeof(int),stream));
        apply(candidate->m[0],2048,a,g);
        apply(candidate->m[1],2048,a,u);
        swiglu<<<1,512,0,stream>>>(g,u,(signed char*)b,unit,reject,shift);
        apply(candidate->m[2],512,b,result);
        I y[2048],step;
        int overflow;
        check(cudaMemcpyAsync(y,result,sizeof y,cudaMemcpyDeviceToHost,stream));
        check(cudaMemcpyAsync(&step,unit,sizeof step,cudaMemcpyDeviceToHost,stream));
        check(cudaMemcpyAsync(&overflow,reject,sizeof overflow,cudaMemcpyDeviceToHost,stream));
        sync();
        if(overflow) return false;
        uint32_t words[2048];
        for(int i=0;i<2048;++i) words[i]=wire(y[i],step);
        std::memcpy(out,words,sizeof words);
        return true;
    }
};

static U hash(const void* data) {
    U r=14695981039346656037ULL;
    auto b=(const uint8_t*)data;
    for(int i=0;i<8192;++i) r=(r^b[i])*1099511628211ULL;
    return r;
}
} // namespace oz_native

extern "C" bool oz_native_row(int id,const uint8_t* blob,const void* x,void* out) {
    using namespace oz_native;
    static std::mutex lock;
    std::lock_guard<std::mutex> guard(lock);
    static const bool fit=std::getenv("OZ_H32_GRID")!=nullptr;
    static Context ctx;
    int device;
    check(cudaGetDevice(&device));
    if(device!=ctx.device || !blob || id<0 || id>=256) return false;
    bool hit=false,ok=false;
    try {
        ok=ctx.run(id,blob,x,out,fit,hit);
    } catch(const std::overflow_error&) {
        ok=false;
    }
    std::fprintf(stderr,"OZ_ROW %d %d %d %016llx %016llx\n",id,int(hit),int(ok),
                 (unsigned long long)hash(x),ok?(unsigned long long)hash(out):0ULL);
    return ok;
}
