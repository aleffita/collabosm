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

    def offer(
        self, key: Extent, ready: int, delta: int, duration: int, p: int = 1, q: int = 1
    ) -> Lease | None:
        if duration <= 0:
            raise ValueError("non-positive duration")
        tick = phase(max(ready, ready - delta), delta, p, q)
        if tick is None:
            return None
        start = tick + delta
        end = start + duration
        for ring in self.rings:
            if len(ring) >= self.slots or any(x.start < end and x.end > start for x in ring):
                continue
            self.serial += 1
            lease = Lease(key, start, end, self.serial)
            ring.append(lease)
            return lease
        return None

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
