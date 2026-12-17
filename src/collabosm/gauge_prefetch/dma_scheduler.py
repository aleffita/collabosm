"""Half-open [start, stop) PCIe DMA ring scheduler with nested-period phase pruning."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


def nested_period_compatible(p: int, q: int, delta: int) -> bool:
    """Return True iff p | tau and q | (tau + delta) has a solution, i.e. gcd(p, q) | delta."""
    if p <= 0 or q <= 0:
        raise ValueError("Periods p and q must be positive")
    return delta % math.gcd(p, q) == 0


def conflicts_half_open(t: int, delta: int, duration: int, start: int, stop: int) -> bool:
    """Return True iff event at [t + delta, t + delta + duration) conflicts with [start, stop).

    Exact integer condition: start - delta - duration + 1 <= t <= stop - delta - 1.
    """
    if duration <= 0 or stop <= start:
        return False
    low_bound = start - delta - duration + 1
    high_bound = stop - delta - 1
    return low_bound <= t <= high_bound


@dataclass(frozen=True, slots=True)
class DmaReservation:
    expert_id: int
    start: int
    duration: int

    @property
    def end(self) -> int:
        return self.start + self.duration


@dataclass
class HalfOpenDmaRing:
    """Half-open [start, stop) PCIe DMA ring scheduler for async expert prefetching."""

    capacity: int
    reservations: list[DmaReservation] = field(default_factory=list)

    def has_conflict(self, t: int, delta: int, duration: int) -> bool:
        """Check whether scheduling at [t + delta, t + delta + duration) conflicts with any active [start, stop)."""
        return any(conflicts_half_open(t, delta, duration, res.start, res.end) for res in self.reservations)

    def try_schedule(
        self,
        expert_id: int,
        t: int,
        delta: int,
        duration: int,
        period_p: int = 1,
        period_q: int = 1,
    ) -> DmaReservation | None:
        """Schedule expert prefetch if phase-compatible, within ring capacity, and conflict-free."""
        if not nested_period_compatible(period_p, period_q, delta):
            return None
        if len(self.reservations) >= self.capacity:
            return None
        if self.has_conflict(t, delta, duration):
            return None
        res = DmaReservation(expert_id=expert_id, start=t + delta, duration=duration)
        self.reservations.append(res)
        return res

    def retire_before(self, tick: int) -> int:
        """Retire all reservations whose half-open end <= tick. Returns count retired."""
        before = len(self.reservations)
        self.reservations = [r for r in self.reservations if r.end > tick]
        return before - len(self.reservations)
