"""Admission for read-only prefetch. Ticks constrain issue, never prove completion."""

from dataclasses import dataclass
from math import gcd


def phase(ready: int, delta: int, p: int, q: int) -> int | None:
    if p <= 0 or q <= 0:
        raise ValueError("non-positive period")
    g = gcd(p, q)
    if delta % g:
        return None
    modulus = q // g
    first = p * ((-delta // g * pow(p // g, -1, modulus)) % modulus)
    period = p * modulus
    return ready + (first - ready) % period


@dataclass(frozen=True)
class Extent:
    pack: str
    layout: str
    layer: int
    expert: int
    epoch: int


@dataclass(frozen=True)
class Lease:
    key: Extent
    start: int
    end: int
    serial: int


class Prefetch:
    """Bounded independent DMA rings with explicit completion and reader release."""

    def __init__(self, engines: int, slots: int):
        if engines <= 0 or slots <= 0:
            raise ValueError("empty ring")
        self.rings: list[list[Lease]] = [[] for _ in range(engines)]
        self.slots = slots
        self.serial = 0
        self.ready: set[Lease] = set()

    def resident(self, key: Extent) -> Lease | None:
        """Return a reservation even while its transfer is pending. Not a read."""
        return next((x for ring in self.rings for x in ring if x.key == key), None)

    def lane(self, lease: Lease) -> int:
        for i, ring in enumerate(self.rings):
            if lease in ring:
                return i
        raise ValueError("unknown lease")

    def offer(
        self,
        key: Extent,
        ready: int,
        delta: int,
        duration: int,
        p: int = 1,
        q: int = 1,
        *,
        deadline: int | None = None,
        latest: bool = False,
    ) -> Lease | None:
        """Find a transfer fitting a free slot and DMA window. Existing keys get no second reservation."""
        if duration <= 0 or latest and deadline is None:
            raise ValueError("invalid window")
        tick = phase(max(ready, ready - delta), delta, p, q)
        if tick is None or self.resident(key) is not None:
            return None
        first = tick + delta
        period = p // gcd(p, q) * q
        last = None if deadline is None else deadline - duration
        choices = []
        for lane, ring in enumerate(self.rings):
            if len(ring) >= self.slots:
                continue
            t = first
            if latest:
                assert last is not None
                t = last - (last - first) % period
            for x in sorted(ring, key=lambda x: x.start, reverse=latest):
                if x.start < t + duration and x.end > t:
                    limit = x.start - duration if latest else x.end
                    t = limit - (limit - first) % period if latest else limit + (first - limit) % period
            if t >= first and (last is None or t <= last):
                choices.append((-t if latest else t, lane))
        if not choices:
            return None
        value, lane = min(choices)
        start = -value if latest else value
        self.serial += 1
        lease = Lease(key, start, start + duration, self.serial)
        self.rings[lane].append(lease)
        return lease

    def completed(self, lease: Lease) -> None:
        if not any(lease in ring for ring in self.rings):
            raise ValueError("stale DMA completion")
        self.ready.add(lease)

    def demand(self, key: Extent) -> Lease | None:
        """On None the caller must fetch the authoritative extent."""
        return next((x for ring in self.rings for x in ring if x.key == key and x in self.ready), None)

    def last_reader_done(self, lease: Lease) -> None:
        if lease not in self.ready:
            raise ValueError("unconfirmed DMA")
        self.ready.remove(lease)
        next(ring for ring in self.rings if lease in ring).remove(lease)


def b4_rank(values: tuple[int, int, int, int]) -> list[int]:
    """Rank exact numerators without computing or flooring 12*x+sum(x)."""
    return sorted(range(4), key=lambda i: -values[i])


def two_continuations(a, b, resident, after_a: int, after_b: int):
    """Minimum pre-reveal pages for two exhaustive scenarios and unit-cost pages.

    The result is a hint set when only a sample of possible continuations is
    provided. Never authorizes one continuation or changes a demand.
    """
    if type(after_a) is not int or type(after_b) is not int or min(after_a, after_b) < 0:
        raise ValueError("invalid post-reveal capacity")
    have = set(resident)
    left = [p for p in dict.fromkeys(a) if p not in have]
    right = [p for p in dict.fromkeys(b) if p not in have]
    s, t = set(left), set(right)
    shared = [p for p in left if p in t]
    k0 = max(0, len(left) - after_a)
    k1 = max(0, len(right) - after_b)
    chosen = shared[: max(k0, k1)]
    h = len(chosen)
    chosen += [p for p in left if p not in t][: max(0, k0 - h)]
    chosen += [p for p in right if p not in s][: max(0, k1 - h)]
    return tuple(chosen)
