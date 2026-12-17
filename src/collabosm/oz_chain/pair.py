"""Exact two-site factor. Python words run left to right in chronological order.

Formal correspondence: ChainPair.factor and .recover, ChainSpectral.jump_correct,
ChainQuadratic.concrete. No scale, square root approximation or modulus is needed.
"""

from __future__ import annotations

from dataclasses import dataclass

from .fold import Vector, checked, dot
from .parabola import State


@dataclass(frozen=True, slots=True)
class Return:
    """A unimodular block acting on (height at B, height at A)."""

    a: int = 1
    b: int = 0
    c: int = 0
    d: int = 1

    def __post_init__(self):
        checked((self.a, self.b, self.c, self.d), 4)
        if self.a * self.d - self.b * self.c != 1:
            raise ValueError("matrix must have determinant one")

    @property
    def trace(self) -> int:
        return self.a + self.d

    @property
    def axis(self) -> tuple[int, int, int, int]:
        """Coordinates of 2M - tr(M)I in the repository's Hyb4 basis."""
        return 0, 2 * self.c, -self.b - self.c, self.d - self.a

    @property
    def hybrid(self) -> tuple[int, int, int, int] | None:
        if (self.a - self.d) % 2 or (self.b + self.c) % 2:
            return None
        return (self.a + self.d) // 2, self.c, -(self.b + self.c) // 2, (self.d - self.a) // 2

    @property
    def phase(self) -> tuple[int, int]:
        return (self.a + self.b) & 1, (self.c + self.d) & 1

    def then(self, later: Return) -> Return:
        return Return(
            later.a * self.a + later.b * self.c,
            later.a * self.b + later.b * self.d,
            later.c * self.a + later.d * self.c,
            later.c * self.b + later.d * self.d,
        )

    def inverse(self) -> Return:
        return Return(self.d, -self.b, -self.c, self.a)

    def apply(self, u: int, v: int) -> tuple[int, int]:
        checked((u, v), 2)
        return self.a * u + self.b * v, self.c * u + self.d * v

    def power(self, n: int) -> Return:
        """Binary powering in Z[t]/(t² - trace*t + 1), including trace ±2."""
        if type(n) is not int:
            raise ValueError("integer exponent required")
        if n < 0:
            return self.inverse().power(-n)
        x, y, t = 1, 0, self.trace
        for bit in bin(n)[2:]:
            x, y = x * x - y * y, y * (2 * x + t * y)
            if bit == "1":
                x, y = -y, x + t * y
        return Return(x + y * self.a, y * self.b, y * self.c, x + y * self.d)


def compile_word(distance: int, word: str) -> Return:
    """The argument is the squared Euclidean distance, not its square root."""
    if type(distance) is not int or distance <= 0 or type(word) is not str or set(word) - set("AB"):
        raise ValueError("expected positive squared distance and an AB word")
    a, b, c, d = 1, 0, 0, 1
    for letter in word:
        if letter == "A":
            a, b = a + distance * c, b + distance * d
        else:
            c, d = c + distance * a, d + distance * b
    return Return(a, b, c, d)


@dataclass(frozen=True, slots=True)
class Pair:
    first: Vector
    second: Vector

    def __post_init__(self):
        checked(self.first, len(self.first))
        checked(self.second, len(self.first))
        if self.first == self.second:
            raise ValueError("a pair requires distinct sites")

    @property
    def distance(self) -> int:
        return sum((a - b) ** 2 for a, b in zip(self.first, self.second, strict=True))

    def sample(self, state: State) -> tuple[int, int]:
        return state.probe(self.second), state.probe(self.first)

    def restore(self, state: State, u: int, v: int) -> State:
        """Return the unique displacement if the heights admit an integral lift."""
        checked((u, v), 2)
        old_u, old_v = self.sample(state)
        d = self.distance
        du, ru = divmod(u - old_u, d)
        dv, rv = divmod(v - old_v, d)
        if ru or rv:
            raise ValueError("height displacement outside the lattice")
        a, b = self.first, self.second
        x = tuple(k + du * s + dv * t for k, s, t in zip(state.x, a, b, strict=True))
        return State(x, state.r + du * dot(a, a) + dv * dot(b, b), state.m + du + dv)

    def jump(self, state: State, word: str, n: int = 1) -> State:
        transform = compile_word(self.distance, word).power(n)
        return self.restore(state, *transform.apply(*self.sample(state)))
