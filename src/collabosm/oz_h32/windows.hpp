#pragma once
#include <algorithm>
#include <cstdint>

// A controller for a *linear* leftover proposal after the model and fair-share
// caps. It never adds a token or bypasses target verification.
namespace oz {
inline int window(int t, int64_t left, bool lone, int64_t rounds, int64_t offered, int64_t kept) {
    if (t<=1) return 1;
    t=(int)std::min<int64_t>(t,std::max<int64_t>(1,left));
    // Never penalize a lone lane. Probe the model's original decision every
    // eighth window. Keep the observed acceptance plus one exploratory draft.
    if(lone || rounds<3 || (rounds&7)==7 || offered<kept || offered-kept<rounds) return t;
    int64_t allowance=2+(kept+rounds-1)/rounds;
    return (int)std::min<int64_t>(t,allowance);
}
} // namespace oz
