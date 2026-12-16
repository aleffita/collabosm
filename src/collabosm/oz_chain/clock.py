"""A faithful integral subfamily of the fold, with a parabolic boundary."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import groupby


@dataclass(frozen=True, slots=True)
class Clock:
    x: int = 0
    m: int = 1

    def __post_init__(self):
        if type(self.x) is not int or type(self.m) is not int or not -self.m < self.x < self.m:
            raise ValueError("outside the forward cone")

    def advance(self, side: bool, count: int = 1) -> Clock:
        """Closed form on any run of a single generator."""
        if type(side) is not bool or type(count) is not int or count < 0:
            raise ValueError("invalid run")
        distance = (self.m - self.x if side else self.m + self.x) * count
        return Clock(self.x + (distance if side else -distance), self.m + distance)

    def address(self, path: tuple[bool, ...]) -> Clock:
        p = self
        for side, steps in groupby(path):
            p = p.advance(side, sum(1 for _ in steps))
        return p

    def runs(self) -> tuple[tuple[bool, int], ...]:
        """Latest run first. Reject points in a gap of the limit set."""
        x, m = self.x, self.m
        out = []
        while x:
            side = x > 0
            gap = m - abs(x)
            count = (m + abs(x) - 1) // (2 * gap)
            if count == 0:
                raise ValueError("unreachable clock")
            out.append((side, count))
            x += (-1 if side else 1) * count * gap
            m -= count * gap
        if m != 1:
            raise ValueError("nonprimitive endpoint")
        return tuple(out)


def cylinder(path: tuple[bool, ...]) -> tuple[Fraction, Fraction]:
    """All possible projective images of the closed starting cone."""
    def edge(x: int) -> Fraction:
        m = 1
        for s in path:
            if type(s) is not bool:
                raise ValueError("not a bit")
            x, m = (m, 2 * m - x) if s else (-m, 2 * m + x)
        return Fraction(x, m)

    return edge(-1), edge(1)


def stop(path: tuple[bool, ...], band: tuple[Fraction, Fraction]) -> tuple[int, bool] | None:
    """Shortest known suffix forcing inclusion or exclusion for the entire initial cone."""
    a, b = band
    if a > b:
        raise ValueError("reversed band")
    # The matrix of the known suffix grows on the right as older edges arrive.
    p, q, r, s = 1, 0, 0, 1
    for n in range(len(path) + 1):
        lo, hi = Fraction(q - p, s - r), Fraction(q + p, s + r)
        if a <= lo and hi <= b:
            return n, True
        if hi < a or b < lo:
            return n, False
        if n < len(path):
            side = path[-n - 1]
            if type(side) is not bool:
                raise ValueError("not a bit")
            sign = 1 if side else -1
            p, q, r, s = -sign * q, sign * p + 2 * q, -sign * s, sign * r + 2 * s
    return None
