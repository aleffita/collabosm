"""Integral paraboloid lift and exact inverse from an endpoint alone.

x, r, m are homogeneous coordinates. Division is used only for the
discrete Voronoi decision in the inverse. The forward operation is
integer addition and multiplication. No fitted parameter is present.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .fold import Vector, Write, checked, dot


def lift(a: Vector) -> Write:
    """In the incidence representation u=(a,|a|²,1), w=(-2a,1,|a|²)."""
    checked(a, len(a))
    return Write((*(-2 * j for j in a), 1), (*a, dot(a, a)))


@dataclass(frozen=True, slots=True)
class State:
    x: Vector
    r: int
    m: int

    def __post_init__(self):
        if not self.x or type(self.r) is not int or type(self.m) is not int or self.m <= 0:
            raise ValueError("invalid integral state")
        checked(self.x, len(self.x))

    @classmethod
    def genesis(cls, d: int) -> State:
        return cls((0,) * d, 1, 1)

    @property
    def vector(self) -> Vector:
        return (*self.x, self.r, self.m)

    @property
    def discriminant(self) -> int:
        return self.m * self.r - dot(self.x, self.x)

    def probe(self, a: Vector) -> int:
        checked(a, len(self.x))
        return self.r - 2 * dot(a, self.x) + self.m * dot(a, a)

    def _move(self, a: Vector, count: int) -> State:
        norm = dot(a, a)
        height = self.r - 2 * dot(a, self.x) + self.m * norm
        if height <= 0:
            raise ValueError("outside positive cone")
        z = count * height
        return State(
            tuple(x + z * t for x, t in zip(self.x, a, strict=True)), self.r + z * norm, self.m + z
        )

    def advance(self, a: Vector, count: int = 1) -> State:
        """Analytic power for any consecutive run at the same site."""
        checked(a, len(self.x))
        if type(count) is not int or count < 0:
            raise ValueError("invalid run")
        return self._move(a, count)

    def nearest(self) -> Vector:
        """Unique last address on the nonempty orbit. Reject Voronoi walls."""
        m = self.m
        half = m >> 1
        a = tuple((x + half) // m for x in self.x)
        if not (m & 1) and any(2 * abs(x - m * j) == m for x, j in zip(self.x, a, strict=True)):
            raise ValueError("Voronoi wall")
        return a

    def peel(self) -> tuple[Vector, State]:
        """Produce a candidate edge. Validate membership by returning to genesis."""
        if self.m == 1:
            raise ValueError("empty or invalid state")
        a = self.nearest()
        return a, self._move(a, -1)

    def history(self, limit: int) -> tuple[Vector, ...]:
        """Chronological path from this endpoint. Refuse unreachable inputs."""
        if type(limit) is not int or limit < 0:
            raise ValueError("invalid limit")
        end = State.genesis(len(self.x))
        p = self
        result = []
        while p.m > 1:
            if len(result) == limit:
                raise ValueError("path exceeds depth limit")
            a, p = p.peel()
            result.append(a)
        if p != end:
            raise ValueError("endpoint has no path to genesis")
        return tuple(reversed(result))

    def translate(self, t: Vector) -> State:
        checked(t, len(self.x))
        return State(
            tuple(x + self.m * y for x, y in zip(self.x, t, strict=True)),
            self.r + 2 * dot(self.x, t) + self.m * dot(t, t),
            self.m,
        )


def trace(d: int, addresses: Iterable[Vector]) -> State:
    p = State.genesis(d)
    for a in addresses:
        p = p.advance(a)
    return p
