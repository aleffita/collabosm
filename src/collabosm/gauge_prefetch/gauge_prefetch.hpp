#pragma once

// Deterministic Bidirectional Markovian Gauge Prefetcher & Half-Open DMA Scheduler
// Clean C++17 / CUDA header for Basalt-Ada expert_tier / dec_moe async copy stream.

#include <cstdint>

#if defined(__CUDACC__)
#define GP_HD __host__ __device__
#else
#define GP_HD
#endif

namespace collabosm {
namespace gauge_prefetch {

enum class Sector : uint8_t {
    Elliptic = 0,   // N(p) > 0 (38 of 81)
    Parabolic = 1,  // N(p) == 0 (23 of 81, abstention)
    Hyperbolic = 2  // N(p) < 0 (20 of 81)
};

// K3 4-trit quadratic form: N(p) = p1^2 + p2^2 + 2*p2*p3 - p4^2
GP_HD constexpr int32_t det_cx_norm(int32_t p1, int32_t p2, int32_t p3, int32_t p4) noexcept {
    return p1 * p1 + p2 * p2 + 2 * p2 * p3 - p4 * p4;
}

GP_HD constexpr Sector classify_sector(int32_t p1, int32_t p2, int32_t p3, int32_t p4) noexcept {
    const int32_t n = det_cx_norm(p1, p2, p3, p4);
    if (n > 0) return Sector::Elliptic;
    if (n == 0) return Sector::Parabolic;
    return Sector::Hyperbolic;
}

// 4-point Walsh-Hadamard butterfly (add/sub only). walsh4(walsh4(v)) == 4 * v.
GP_HD inline void walsh4(int32_t& a, int32_t& b, int32_t& c, int32_t& d) noexcept {
    const int32_t a1 = a + b;
    const int32_t b1 = a - b;
    const int32_t c1 = c + d;
    const int32_t d1 = c - d;
    a = a1 + c1;
    b = b1 + d1;
    c = a1 - c1;
    d = b1 - d1;
}

// Index-2 nilpotent epsilon-tangent (epsilon^2 = 0): val + epsilon * der
struct DualInt {
    int64_t val;
    int64_t der;

    GP_HD constexpr DualInt(int64_t v = 0, int64_t d = 0) noexcept : val(v), der(d) {}

    GP_HD constexpr DualInt operator+(const DualInt& o) const noexcept {
        return DualInt(val + o.val, der + o.der);
    }

    GP_HD constexpr DualInt operator-(const DualInt& o) const noexcept {
        return DualInt(val - o.val, der - o.der);
    }

    GP_HD constexpr DualInt operator*(const DualInt& o) const noexcept {
        return DualInt(val * o.val, der * o.val + val * o.der);
    }
};

// Birkhoff contraction: (16 * B_4 * v) >> 4, where 16 * B_4 = 12 * I_4 + J_4.
GP_HD inline void birkhoff_contract_4(int32_t& v0, int32_t& v1, int32_t& v2, int32_t& v3) noexcept {
    const int32_t s = v0 + v1 + v2 + v3;
    v0 = (12 * v0 + s) >> 4;
    v1 = (12 * v1 + s) >> 4;
    v2 = (12 * v2 + s) >> 4;
    v3 = (12 * v3 + s) >> 4;
}

// Half-open [l, h) PCIe DMA conflict check:
// Event at [t + delta, t + delta + duration) conflicts with [l, h) iff
// l - delta - duration + 1 <= t <= h - delta - 1.
GP_HD constexpr bool conflicts_half_open(
    int64_t t, int64_t delta, int64_t duration, int64_t l, int64_t h) noexcept {
    if (duration <= 0 || h <= l) return false;
    const int64_t low = l - delta - duration + 1;
    const int64_t high = h - delta - 1;
    return (t >= low) && (t <= high);
}

GP_HD constexpr int64_t gcd_i64(int64_t a, int64_t b) noexcept {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        const int64_t tmp = a % b;
        a = b;
        b = tmp;
    }
    return a;
}

// Nested-period phase check: p | tau and q | (tau + delta) iff gcd(p, q) | delta.
GP_HD constexpr bool nested_period_compatible(int64_t p, int64_t q, int64_t delta) noexcept {
    if (p <= 0 || q <= 0) return false;
    return (delta % gcd_i64(p, q)) == 0;
}

struct DmaReservation {
    int32_t expert_id;
    int64_t start;
    int64_t duration;
};

template <uint32_t Capacity>
class HalfOpenDmaRing {
public:
    static_assert(Capacity > 0, "HalfOpenDmaRing capacity must be > 0");

    GP_HD constexpr HalfOpenDmaRing() noexcept : count_(0), slots_{} {}

    GP_HD bool has_conflict(int64_t t, int64_t delta, int64_t duration) const noexcept {
        for (uint32_t i = 0; i < count_; ++i) {
            const auto& r = slots_[i];
            if (conflicts_half_open(t, delta, duration, r.start, r.start + r.duration)) {
                return true;
            }
        }
        return false;
    }

    GP_HD bool try_schedule(
        int32_t expert_id,
        int64_t t,
        int64_t delta,
        int64_t duration,
        int64_t period_p = 1,
        int64_t period_q = 1) noexcept {
        if (!nested_period_compatible(period_p, period_q, delta)) return false;
        if (count_ >= Capacity) return false;
        if (has_conflict(t, delta, duration)) return false;
        slots_[count_++] = DmaReservation{expert_id, t + delta, duration};
        return true;
    }

    GP_HD uint32_t retire_before(int64_t tick) noexcept {
        uint32_t write_idx = 0;
        uint32_t retired = 0;
        for (uint32_t i = 0; i < count_; ++i) {
            if (slots_[i].start + slots_[i].duration > tick) {
                slots_[write_idx++] = slots_[i];
            } else {
                ++retired;
            }
        }
        count_ = write_idx;
        return retired;
    }

    GP_HD uint32_t size() const noexcept { return count_; }

private:
    uint32_t count_;
    DmaReservation slots_[Capacity];
};

}  // namespace gauge_prefetch
}  // namespace collabosm
