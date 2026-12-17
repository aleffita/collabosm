"""Integer wall certificates on lattice paths.

The geometric state is authoritative. These readers decide observations
without imposing a width limit on the unobserved coordinates.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .fold import Vector, checked, dot
from .parabola import State

Box = tuple[Vector, Vector]


def sign(x: int) -> int:
    return (x > 0) - (x < 0)


@dataclass(frozen=True, slots=True)
class Failure:
    """A constant old prefix that refutes a positive suffix certificate."""

    site: Vector
    repetitions: int

    def state(self) -> State:
        return State.genesis(len(self.site)).advance(self.site, self.repetitions)


@dataclass(frozen=True, slots=True)
class Wall:
    s: Vector
    z: int
    c: int

    def __post_init__(self):
        if not self.s or type(self.z) is not int or type(self.c) is not int:
            raise ValueError("expected integral observation")
        checked(self.s, len(self.s))

    def score(self, p: State) -> int:
        return dot(self.s, p.x) + self.z * p.r + self.c * p.m

    def test(self, a: Vector) -> int:
        checked(a, len(self.s))
        return dot(self.s, a) + self.z * dot(a, a) + self.c

    def pull(self, a: Vector) -> Wall:
        t = self.test(a)
        return Wall(
            tuple(s - 2 * t * v for s, v in zip(self.s, a, strict=True)),
            self.z + t,
            self.c + t * dot(a, a),
        )

    def opposite(self) -> Wall:
        return Wall(tuple(-x for x in self.s), -self.z, -self.c)

    def translate(self, t: Vector) -> Wall:
        """Contragredient to State.translate."""
        checked(t, len(self.s))
        return Wall(
            tuple(a - 2 * self.z * b for a, b in zip(self.s, t, strict=True)),
            self.z,
            self.c - dot(self.s, t) + self.z * dot(t, t),
        )

    def adverse(self, domain: Box | None = None) -> Vector:
        """Return a minimizing site, or an explicit negative site when unbounded below."""
        d = len(self.s)
        z = self.z
        if domain is None:
            if z > 0:
                return tuple((z - s) // (2 * z) for s in self.s)
            if z == 0 and not any(self.s):
                return (0,) * d
            i = max(range(d), key=lambda j: abs(self.s[j]))
            v = (abs(self.c) + 1) * (-1 if self.s[i] > 0 else 1)
            return (0,) * i + (v,) + (0,) * (d - i - 1)
        lo, hi = domain
        checked(lo, d)
        checked(hi, d)
        values = []
        for s, x, y in zip(self.s, lo, hi, strict=True):
            if x > y:
                raise ValueError("empty site interval")
            if z > 0:
                values.append(min(y, max(x, (z - s) // (2 * z))))
            else:
                values.append(x if z * x * x + s * x <= z * y * y + s * y else y)
        return tuple(values)

    def obstruction(self, domain: Box | None = None) -> Failure | None:
        """None iff this wall is strictly positive on every finite past.

        The past may be empty. A refutation only needs one repeated site.
        The domain describes allowed older events, independently of the
        already known suffix.
        """
        site = self.adverse(domain)
        base = self.z + self.c
        if base <= 0:
            return Failure(site, 0)
        step = (1 + dot(site, site)) * self.test(site)
        if step >= 0:
            return None
        return Failure(site, (base - 1) // (-step) + 1)

    def forced(self, domain: Box | None = None) -> int | None:
        """Strict positive, strict negative, identically zero, or undecided."""
        if self.obstruction(domain) is None:
            return 1
        if self.opposite().obstruction(domain) is None:
            return -1
        if self.z + self.c == 0 and self.test(self.adverse(domain)) == 0:
            opposite = self.opposite()
            if opposite.test(opposite.adverse(domain)) == 0:
                return 0
        return None

    def stop(self, newest_first: Iterable[Vector], domain: Box | None = None) -> tuple[int, int] | None:
        """Shortest suffix deciding the sign for the whole older-past domain."""
        w = self
        side = w.forced(domain)
        if side is not None:
            return 0, side
        for depth, site in enumerate(newest_first, 1):
            w = w.pull(site)
            side = w.forced(domain)
            if side is not None:
                return depth, side
        return None


def excess(s: Vector) -> int:
    """Sharp excess max_x(-s·x-|x|²) on the entire integer lattice."""
    checked(s, len(s))
    return sum(x * x // 4 for x in s)


@dataclass(frozen=True, slots=True)
class Tile:
    """The exact side at every integer threshold, with one possible open tie."""

    value: int | None = None
    tie: int | None = None

    def __post_init__(self):
        if self.value is not None and type(self.value) is not int:
            raise ValueError("noninteger tile")
        if self.tie is not None and (
            self.value is None or type(self.tie) is not int or abs(self.tie) > 1
        ):
            raise ValueError("invalid tie")

    def append(self, later: Tile) -> Tile:
        if self.value is None or later.tie is not None:
            return later
        if later.value is None:
            return self
        if self.value == later.value:
            return self
        return Tile(later.value, sign(self.value - later.value))

    def query(self, c: int, older: int | None = None) -> int | None:
        """With no supplied past, None means read an older tile."""
        if type(c) is not int:
            raise TypeError("threshold must be integral")
        if self.value is None:
            return older
        if self.value != c:
            return sign(self.value - c)
        return older if self.tie is None else self.tie

    def decide(self, c: int) -> int:
        result = self.query(c, sign(-c))
        if result is None:
            raise ArithmeticError("unreachable open result at genesis")
        return result


def summarize(s: Vector, path: Iterable[Vector]) -> Tile:
    if not s or excess(s) > 1:
        raise ValueError("direction needs the general wall test")
    tile = Tile()
    for a in path:
        checked(a, len(s))
        tile = tile.append(Tile(dot(s, a)))
    return tile


def classify(s: Vector, c: int, events: Sequence[Vector]) -> tuple[int, int]:
    """Read as few sites as possible on the full lattice. Events are chronological."""
    if not s or type(c) is not int:
        raise ValueError("expected direction and integer threshold")
    checked(s, len(s))
    if not any(s):
        return sign(-c), 0
    if excess(s) <= 1:
        for n, a in enumerate(reversed(events), 1):
            checked(a, len(s))
            value = dot(s, a)
            if value != c:
                return sign(value - c), n
        return sign(-c), len(events)
    wall = Wall(s, 0, -c)
    for n, a in enumerate(reversed(events), 1):
        wall = wall.pull(a)
        side = wall.forced()
        if side is not None:
            return side, n
    return sign(wall.z + wall.c), len(events)
