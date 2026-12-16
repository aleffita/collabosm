"""Integral incidence transport on affine value space.

All coordinates survive. A finite ring is part of the operator contract,
never a reconstruction rule for an unbounded integer. Vectors below are
immutable. The last coordinate is the homogeneous coordinate.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import combinations

Vector = tuple[int, ...]
Matrix = tuple[Vector, ...]
Ring = int | None


def residue(x: int, modulus: Ring) -> int:
    if type(x) is not int:
        raise TypeError("integer coordinates only")
    if modulus is None:
        return x
    if type(modulus) is not int or modulus < 2:
        raise ValueError("specify a modulus of at least two")
    return x % modulus


def checked(x: Vector, size: int) -> Vector:
    if type(x) is not tuple or len(x) != size or any(type(v) is not int for v in x):
        raise ValueError("wrong integral fibre")
    return x


def dot(a: Vector, b: Vector) -> int:
    return sum(t * u for t, u in zip(a, b, strict=True))


def axpy(a: Vector, b: Vector, c: int, modulus: Ring) -> Vector:
    return tuple(residue(x + c * y, modulus) for x, y in zip(a, b, strict=True))


def apply(a: Matrix, x: Vector, modulus: Ring = None) -> Vector:
    return tuple(residue(dot(row, x), modulus) for row in a)


def transpose(a: Matrix) -> Matrix:
    return tuple(zip(*a, strict=True))


def compose(later: Matrix, earlier: Matrix, modulus: Ring = None) -> Matrix:
    cols = transpose(earlier)
    return tuple(apply(cols, row, modulus) for row in later)


def axis(size: int, j: int) -> Vector:
    if not 0 <= j < size:
        raise IndexError(j)
    return (0,) * j + (1,) + (0,) * (size - j - 1)


def identity(size: int) -> Matrix:
    return tuple(axis(size, i) for i in range(size))


@dataclass(frozen=True, slots=True)
class Write:
    k: Vector
    v: Vector

    def __post_init__(self):
        if not self.k:
            raise ValueError("empty fibre")
        checked(self.k, len(self.k))
        checked(self.v, len(self.k))

    @property
    def u(self) -> Vector:
        return (*self.v, 1)

    @property
    def w(self) -> Vector:
        return (*self.k, -dot(self.k, self.v))

    def act(self, x: Vector, modulus: Ring = None, *, inverse=False, dual=False) -> Vector:
        """Use dual=True for the cotangent lift. dual + inverse gives the transpose."""
        checked(x, len(self.u))
        u, w = (self.w, self.u) if dual else (self.u, self.w)
        c = dot(w, x)
        return axpy(x, u, -c if inverse != dual else c, modulus)


def walk(
    path: Sequence[Write], x: Vector, modulus: Ring = None, *, inverse=False, dual=False
) -> Vector:
    """Retract in reverse chronological order. No saved activation is required."""
    x = tuple(residue(y, modulus) for y in x)
    for event in (reversed(path) if inverse else path):
        x = event.act(x, modulus, inverse=inverse, dual=dual)
    return x


def response(path: Sequence[Write], q: Vector, modulus: Ring = None) -> Vector:
    """Return the displacement of the lifted query, including its vertical component."""
    ray = (*q, 0)
    return axpy(walk(path, ray, modulus), ray, -1, modulus)


def matrix(path: Iterable[Write], d: int, modulus: Ring = None) -> Matrix:
    """Column recurrence in row-major form. The last row is part of the operator."""
    if d < 1:
        raise ValueError("empty fibre")
    p = identity(d + 1)
    for e in path:
        if len(e.k) != d:
            raise ValueError("incompatible event")
        context = apply(transpose(p), e.w, modulus)
        p = tuple(axpy(row, context, u, modulus) for row, u in zip(p, e.u, strict=True))
    return p


def homogeneous(path: Sequence[Write], q: Vector, degree: int, modulus: Ring = None) -> Vector:
    """Small reference only. Evaluate one graded term by enumerating positions."""
    if len(path) > 16:
        raise ValueError("explicit enumeration is only for small witnesses")
    total = (0,) * (len(q) + 1)
    for group in combinations(path, degree):
        z = (*q, 0)
        for e in group:
            c = dot(e.w, z)
            z = tuple(residue(a * c, modulus) for a in e.u)
        total = axpy(total, z, 1, modulus)
    return total


@dataclass(frozen=True, slots=True)
class Cut:
    before: Matrix
    after: Matrix
    endpoint: Matrix
    event: Write
    modulus: Ring

    @classmethod
    def prepare(cls, events: Sequence[Write], pivot: int, modulus: Ring = None) -> Cut:
        if not 0 <= pivot < len(events):
            raise IndexError(pivot)
        d = len(events[pivot].k)
        return cls(
            matrix(events[:pivot], d, modulus),
            matrix(events[pivot + 1 :], d, modulus),
            matrix(events, d, modulus),
            events[pivot],
            modulus,
        )

    def repair(self, updated: Write) -> Matrix:
        """Use the old cut and two outer products. The old path is never fetched."""
        t = transpose(self.before)
        p = self.endpoint
        for sign, e in ((-1, self.event), (1, updated)):
            a = apply(self.after, e.u, self.modulus)
            b = apply(t, e.w, self.modulus)
            p = tuple(axpy(row, b, sign * v, self.modulus) for row, v in zip(p, a, strict=True))
        return p


@dataclass(frozen=True, slots=True)
class Chart:
    """Invertible affine change of origin, orientation and coordinate order."""

    order: Vector
    signs: Vector
    shift: Vector

    def __post_init__(self):
        n = len(self.order)
        checked(self.order, n)
        checked(self.signs, n)
        checked(self.shift, n)
        if not n or sorted(self.order) != list(range(n)) or any(abs(s) != 1 for s in self.signs):
            raise ValueError("not a signed permutation")

    def linear(self, x: Vector) -> Vector:
        checked(x, len(self.order))
        return tuple(u * x[i] for u, i in zip(self.signs, self.order, strict=True))

    def point(self, p: Vector, modulus: Ring = None) -> Vector:
        return (*axpy(self.linear(p[:-1]), self.shift, p[-1], modulus), residue(p[-1], modulus))

    def event(self, e: Write) -> Write:
        return Write(self.linear(e.k), self.point(e.u)[:-1])

    def inverse(self) -> Chart:
        order = tuple(self.order.index(i) for i in range(len(self.order)))
        return Chart(
            order,
            tuple(self.signs[i] for i in order),
            tuple(-self.signs[i] * self.shift[i] for i in order),
        )


def in_charts(
    events: Sequence[Write], charts: Sequence[Chart], x: Vector, modulus: Ring = None
) -> Vector:
    """Explicit transports between *different* charts at all consecutive vertices."""
    if len(charts) != len(events) + 1:
        raise ValueError("one chart per vertex required")
    p = charts[0].point(x, modulus)
    for i, e in enumerate(events):
        y = charts[i].inverse().point(p, modulus)
        p = charts[i + 1].event(e).act(charts[i + 1].point(y, modulus), modulus)
    return charts[-1].inverse().point(p, modulus)


def add_register(d: int, dst: int, src: int, coefficient: int = 1) -> tuple[Write, Write]:
    """Two transvections implement r[dst] += c*r[src] and preserve the vertical coordinate."""
    if dst == src:
        raise ValueError("an elementary shear needs distinct registers")
    k = axis(d, src)
    return (
        Write(k, tuple(coefficient * x for x in axis(d, dst))),
        Write(tuple(-x for x in k), (0,) * d),
    )
