"""Stationary integer attention on HGC's eight ternary coordinates.

Addresses are little-endian centred radix three. The frame carried by
an edge maps a predecessor's coordinates to the current local frame.
The table holds a mass and a signed numerator per output component.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cache
from struct import Struct
from typing import NamedTuple

L = 3**4
CELLS = L * L
EVENT = Struct("<BBBBbb2x")
MAT = {
    "dot": ((4, 2, 1), (2, 2, 2), (1, 2, 4)),
    "phase": ((2, 1, 1), (1, 2, 1), (1, 1, 2)),
    "address": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
}
ADJ = {
    "dot": (6, ((4, -6, 2), (-6, 15, -6), (2, -6, 4))),
    "phase": (4, ((3, -1, -1), (-1, 3, -1), (-1, -1, 3))),
    "address": (1, MAT["address"]),
}


def encode(digits: Sequence[int]) -> int:
    if len(digits) != 8 or any(type(d) is not int or abs(d) > 1 for d in digits):
        raise ValueError("expected eight signed trits")
    return sum((d + 1) * (3**i) for i, d in enumerate(digits))


def decode(k: int) -> tuple[int, ...]:
    if type(k) is not int or not 0 <= k < CELLS:
        raise ValueError("address out of range")
    return tuple((k // (3**i)) % 3 - 1 for i in range(8))


def rotate(k: int, steps: int) -> int:
    """HGC g1 per pair. A g2 turn is two g1 turns."""
    if type(steps) is not int:
        raise TypeError("rotation must be integral")
    d = list(decode(k))
    for _ in range(steps % 4):
        for i in range(0, 8, 2):
            d[i], d[i + 1] = -d[i + 1], d[i]
    return encode(d)


class Read(NamedTuple):
    mass: int
    numerator: int

    def rounded(self) -> int:
        if self.mass <= 0:
            raise ValueError("empty attention support")
        q, r = divmod(self.numerator, self.mass)
        return q + int(2 * r > self.mass or (2 * r == self.mass and q & 1))


class Event(NamedTuple):
    query: int
    key: int
    value: int
    edge: int = 0
    seed: int = 0


def stationary(events: Iterable[Event], start: int = 0) -> list[Event]:
    """Pull each endpoint back to the shared origin once."""
    result = []
    frame = start
    for q, k, v, edge, seed in events:
        if any(type(a) is not int for a in (v, edge, seed)):
            raise TypeError("integer events only")
        frame = (frame + edge) % 4
        result.append(Event(rotate(q, -frame), rotate(k, -frame), v, 0, seed))
    return result


def wire(events: Iterable[Event]) -> bytes:
    return b"".join(
        EVENT.pack(q % L, q // L, k % L, k // L, v, u) for q, k, v, _, u in stationary(events)
    )


def weight(q: int, k: int, mode: str) -> int:
    """Direct full score, independent of the partial transform."""
    a, b = decode(q), decode(k)
    if mode == "dot":
        return 1 << (8 + sum(x * y for x, y in zip(a, b, strict=True)))
    if mode == "phase":
        return 1 << sum(x == y for x, y in zip(a, b, strict=True))
    if mode == "address":
        return int(q == k)
    raise ValueError(mode)


@cache
def table(mode: str) -> tuple[tuple[int, ...], ...]:
    kernel = MAT[mode]

    def cell(q: int, k: int) -> int:
        product = 1
        for _ in range(4):
            product *= kernel[q % 3][k % 3]
            q //= 3
            k //= 3
        return product

    return tuple(tuple(cell(q, k) for k in range(L)) for q in range(L))


def transform(values: Sequence[int], mode: str, inverse: bool, coordinates: range) -> list[int]:
    """Exact lattice transform. Inverse checks divisibility before every division."""
    if len(values) != CELLS:
        raise ValueError("wrong table size")
    scale, matrix = ADJ[mode] if inverse else (1, MAT[mode])
    data = list(values)
    for axis in coordinates:
        if not 0 <= axis < 8:
            raise ValueError("bad trit index")
        step = 3**axis
        for j in range(0, CELLS, 3 * step):
            for i in range(j, j + step):
                a, b, c = data[i], data[i + step], data[i + 2 * step]
                for k, (s, t, u) in enumerate(matrix):
                    q, r = divmod(s * a + t * b + u * c, scale)
                    if r:
                        raise ValueError("coordinate outside the image lattice")
                    data[i + k * step] = q
    return data


class State:
    """Physical cells (q_left, k_right). Numerators may be signed."""

    def __init__(self, mode: str = "dot"):
        self.mode = mode
        self.lut = table(mode)
        self.mass = [0] * CELLS
        self.numerator = [0] * CELLS

    def delta(self, key: int, mass: int, numerator: int) -> None:
        """Apply an additive correction in the common frame."""
        if any(type(x) is not int for x in (key, mass, numerator)) or not 0 <= key < CELLS:
            raise ValueError("integer delta at a valid key required")
        high, low = divmod(key, L)
        for i, w in enumerate(self.lut[low], high * L):
            self.mass[i] += w * mass
            self.numerator[i] += w * numerator

    def read(self, q: int) -> Read:
        if type(q) is not int or not 0 <= q < CELLS:
            raise ValueError("bad query address")
        high, low = divmod(q, L)
        z = n = 0
        for i, w in enumerate(self.lut[high]):
            j = i * L + low
            z += w * self.mass[j]
            n += w * self.numerator[j]
        return Read(z, n)

    def cells(self) -> dict[int, Read]:
        """Recover all grouped keys and moments in the stationary frame."""
        z = transform(self.mass, self.mode, True, range(4))
        n = transform(self.numerator, self.mode, True, range(4))
        return {i: Read(a, b) for i, (a, b) in enumerate(zip(z, n, strict=True)) if a or b}

    def responses(self) -> tuple[list[int], list[int]]:
        return tuple(transform(x, self.mode, False, range(4, 8)) for x in (self.mass, self.numerator))


def evaluate(events: Sequence[Event], mode: str = "dot", *, transpose: bool = False) -> list[Read]:
    """Causal operator or the transpose of the unnormalized value path."""
    f = State(mode)
    rows = stationary(events)
    out = []
    for q, k, v, _, seed in (reversed(rows) if transpose else rows):
        f.delta(q if transpose else k, 1, seed if transpose else v)
        out.append(f.read(k if transpose else q))
    return out[::-1] if transpose else out


def reference(events: Sequence[Event], mode: str) -> list[Read]:
    """Replay all physical transports. No shared-frame shortcut."""
    support = []
    out = []
    for q, k, v, step, _ in events:
        support = [(rotate(x, step), y) for x, y in support]
        support.append((k, v))
        z = n = 0
        for key, value in support:
            w = weight(q, key, mode)
            z += w
            n += w * value
        out.append(Read(z, n))
    return out


def impulse(events: Sequence[Event], idx: int, new_value: int, mode: str) -> list[int]:
    """Change in every unnormalized numerator after replacing one V."""
    if not 0 <= idx < len(events):
        raise IndexError(idx)
    canonical = stationary(events)
    old = canonical[idx]
    return [0] * idx + [
        weight(row.query, old.key, mode) * (new_value - old.value) for row in canonical[idx:]
    ]


@dataclass(frozen=True)
class Segment:
    """The endpoint frame and grouped mass/first moment of an accepted path."""

    frame: int
    length: int
    atoms: tuple[tuple[int, int, int], ...]

    @classmethod
    def fold(cls, events: Iterable[Event]) -> Segment:
        frame = length = 0
        acc = {}
        for _, k, v, edge, _ in events:
            if type(v) is not int or type(edge) is not int:
                raise TypeError("integer events only")
            frame, length = (frame + edge) % 4, length + 1
            x = rotate(k, -frame)
            z, n = acc.get(x, (0, 0))
            acc[x] = z + 1, n + v
        return cls(frame, length, tuple(sorted((k, *p) for k, p in acc.items())))

    def then(self, other: Segment) -> Segment:
        acc = {k: (z, n) for k, z, n in self.atoms}
        for k, z, n in other.atoms:
            x = rotate(k, -self.frame)
            a, b = acc.get(x, (0, 0))
            acc[x] = z + a, n + b
        return Segment(
            (self.frame + other.frame) % 4,
            self.length + other.length,
            tuple(sorted((k, *p) for k, p in acc.items())),
        )

    def apply(self, state: State, start: int = 0, *, remove: bool = False) -> int:
        """Apply or retract this particular fragment at its original cut."""
        sign = -1 if remove else 1
        for k, z, n in self.atoms:
            state.delta(rotate(k, -start), sign * z, sign * n)
        return start % 4 if remove else (start + self.frame) % 4

    def observe(self, query: int, mode: str) -> Read:
        state = State(mode)
        end = self.apply(state)
        return state.read(rotate(query, -end))
