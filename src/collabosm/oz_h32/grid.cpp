// Offline C++17 integer optimizer for the bounded peak ABI.
// Inputs are pre-rotated int64[rows,128]. One invocation per whole matrix.
#include <algorithm>
#include <cstdint>

namespace {
using wide = __int128;
struct Event {
    int64_t key;
    int i, odd;
};

// Distinct magnitudes divided by odd denominators differ by at least
// 1/625 for m=13, hence floor of 1024 times the ratio preserves ties.
static bool solve(const int64_t* u, int m, int8_t* q, int64_t& gain, int64_t limit=0) {
    Event events[128 * 13];
    int n = 0;
    int64_t peak = 0;
    for (int i=0; i<128; ++i) {
        if (u[i] < -(1LL<<40) || u[i] > (1LL<<40)) return false;
        int64_t a = u[i]<0 ? -u[i] : u[i];
        peak = std::max(peak, a);
        if (a) for (int odd=1; odd<2*m; odd+=2)
            events[n++] = {(a << (m==4 ? 6 : 10)) / odd, i, odd};
    }
    std::sort(events, events+n, [](const Event& a, const Event& b){ return a.key>b.key; });
    if(limit){if(limit<peak)return false;peak=limit;}
    int64_t c=0, d=0;
    wide best=0;
    gain=0;
    int cut=0;
    // c <= 1664*2^40, d <= 21632, v=10*m*c < 2^58.
    // 9*d*best <= (9*21632)*(2^40)*2^59 < 2^117, also for
    // headroom (its limit is below 2^40).
    for (int j=0; j<n; ++j) {
        const auto &e=events[j];
        c+=u[e.i]<0 ? -u[e.i] : u[e.i];
        d+=e.odd;
        if (j+1<n && events[j+1].key==e.key) continue;
        const int64_t v=10*m*c;
        if (wide(v)*v <= 9*d*best) continue;
        const int64_t k=std::min(peak,(2*v+9*d)/(18*d));
        const wide score=wide(k)*(2*v-9*d*k);
        if (score>best) {
            gain=k;
            best=score;
            cut=j+1;
        }
    }
    std::fill(q,q+128,int8_t{0});
    for (int j=0; j<cut; ++j) {
        int i=events[j].i;
        q[i]+=u[i]>0 ? 1 : -1;
    }
    return true;
}
}

extern "C" int oz_grid(const int64_t* u, int rows, int m, int8_t* q, int64_t* peak) {
    if (!u || !q || !peak || rows<=0 || (m!=4 && m!=13)) return -1;
    for (int64_t i=0; i<rows; ++i)
        if (!solve(u+128*i, m, q+128*i, peak[i])) return 1;
    return 0;
}


// Unit activations with up to 64 quarters. For other units recheck matrix_bound.
extern "C" int oz_grid_headroom(const int64_t* u, int rows, int m, int8_t* q, int64_t* peak) {
    constexpr int64_t limit=INT64_MAX/(9LL*64*265408);
    if (!u || !q || !peak || rows<=0 || (m!=4 && m!=13)) return -1;
    for (int64_t i=0; i<rows; ++i)
        if (!solve(u+128*i, m, q+128*i, peak[i],limit)) return 1;
    return 0;
}
