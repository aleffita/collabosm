"""Evaluation and deferred values on raw, rotated QSA head payloads.

All arithmetic, including the score scale, is integer. A retained range
per value row is an input certificate. The file reader must bind those
ranges to the same snapshot and layout as the keys before using them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from struct import Struct

from .k8v5 import bounds, half_q24, nearest, score_head

_F32 = Struct("<256I")
_V = Struct("<HHI16B")


def single_q149(word: int) -> int:
    if type(word) is not int or not 0 <= word < 1 << 32:
        raise ValueError("invalid binary32 word")
    e = word >> 23 & 255
    m = word & 0x7FFFFF
    if e == 255:
        raise ValueError("non-finite input")
    a = (((1 << 23) + m) << (e - 1)) if e else m
    return -a if word >> 31 else a


def vector(data: bytes) -> tuple[int, ...]:
    return tuple(map(single_q149, _F32.unpack(data)))


def reduce_query(q: tuple[int, ...]) -> tuple[tuple[int, ...], int]:
    if len(q) != 256 or any(type(x) is not int for x in q):
        raise ValueError("need 256 query coordinates in Q149")
    shift = min(149, min(((x & -x).bit_length() - 1 for x in q if x), default=149))
    return tuple(x >> shift for x in q), 1 << (149 - shift + 24 + 4)


def values(data: bytes) -> tuple[int, ...]:
    if len(data) != 192:
        raise ValueError("expected one Q5_1 value head")
    out = []
    for d, m, high, *low in _V.iter_unpack(data):
        a, b = half_q24(d), half_q24(m)
        # Deliberately iterate by nibble plane for an independent layout check.
        for shift in (0, 4):
            for byte in low:
                out.append(b + a * ((byte >> shift & 15) + 16 * (high & 1)))
                high >>= 1
    return tuple(out)


def value_radius(data: bytes) -> int:
    """Compute a uniform bound from the sixteen encoded affine parameters."""
    if len(data) != 192:
        raise ValueError("expected one Q5_1 value head")
    radius = 0
    for d, m, *_ in _V.iter_unpack(data):
        a, b = half_q24(d), half_q24(m)
        radius = max(radius, abs(b), abs(b + a * 31))
    return radius


@dataclass(frozen=True)
class RangeRow:
    index: int
    score: int
    radius: int


@dataclass(frozen=True)
class Observation:
    components: tuple[int, ...]
    reads: tuple[int, ...]
    exponent_bits: int
    skipped: int


def enclose(
    low: list[int], high: list[int], error: int, zl: int, zh: int, unit: int
) -> tuple[int, ...] | None:
    out = []
    for lower_bound, h in zip(low, high, strict=True):
        a, b = lower_bound - error, h + error
        left = nearest(a, (zl if a < 0 else zh) * unit)
        right = nearest(b, (zh if b < 0 else zl) * unit)
        if left != right:
            return None
        out.append(left)
    return tuple(out)


def delayed(
    metadata: Iterable[RangeRow],
    lookup: Callable[[int], tuple[int, ...]],
    scale: int,
    fraction: int = 24,
    block: int = 4,
    levels: tuple[int, ...] = (48, 72, 112, 168),
) -> Observation:
    """Read V on demand until every admissible suffix gives the same output.

    Every score participates in the normalizer. Omitted contributions keep
    their full signed uncertainty until a complete read or an exact stop.
    The returned components are Q{fraction} in the rotated coordinates.
    """
    rows = list(metadata)
    if not rows or not 0 <= fraction <= 24 or block <= 0 or scale <= 0:
        raise ValueError("invalid support or scale")
    if any(x.radius < 0 for x in rows) or len({x.index for x in rows}) != len(rows):
        raise ValueError("invalid interval or duplicate identity")
    top = max(x.score for x in rows)
    loaded = {}
    for bits in levels:
        schedule, zl, zh, error = [], 0, 0, 0
        for x in rows:
            lower_bound, h = bounds(top - x.score, scale, bits)
            zl += lower_bound
            zh += h
            impact = h * x.radius
            error += impact
            schedule.append((impact, x.index, lower_bound, h, x.radius))
        schedule.sort(reverse=True)
        low, high = [0] * 256, [0] * 256
        for i, (impact, j, lower_bound, h, radius) in enumerate(schedule, 1):
            if j not in loaded:
                loaded[j] = lookup(j)
            v = loaded[j]
            if len(v) != 256 or max(map(abs, v)) > radius:
                raise ValueError("invalid value extent or untrusted sidecar")
            error -= impact
            for d, c in enumerate(v):
                low[d] += (lower_bound if c >= 0 else h) * c
                high[d] += (h if c >= 0 else lower_bound) * c
            if i % block == 0 or i == len(rows):
                ans = enclose(low, high, error, zl, zh, 1 << (24 - fraction))
                if ans is not None:
                    return Observation(ans, tuple(loaded), bits, len(rows) - len(loaded))
    raise ArithmeticError("no rounding certificate at the requested precision")


def directory(q149: tuple[int, ...], rows: list[tuple[bytes, bytes]]) -> tuple[list[RangeRow], int]:
    q, scale = reduce_query(q149)
    return [
        RangeRow(i, score_head(q, k), value_radius(v)) for i, (k, v) in enumerate(rows)
    ], scale
