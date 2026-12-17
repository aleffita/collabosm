"""O(4,4) detCx 38/23/20 sector classifier and Walsh-4 butterfly."""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum


class Sector(StrEnum):
    ELLIPTIC = "elliptic"
    PARABOLIC = "parabolic"
    HYPERBOLIC = "hyperbolic"


def det_cx_norm(p: tuple[int, int, int, int]) -> int:
    """Compute K3 4-trit quadratic form N(p) = p1^2 + p2^2 + 2*p2*p3 - p4^2."""
    p1, p2, p3, p4 = p
    return p1 * p1 + p2 * p2 + 2 * p2 * p3 - p4 * p4


def classify_sector(p: tuple[int, int, int, int]) -> Sector:
    """Classify a 4-trit vector into elliptic (N>0), parabolic (N==0), or hyperbolic (N<0)."""
    n = det_cx_norm(p)
    if n > 0:
        return Sector.ELLIPTIC
    if n == 0:
        return Sector.PARABOLIC
    return Sector.HYPERBOLIC


def pack_trit(t: int) -> int:
    """Pack a single trit {-1, 0, +1} into 2 bits: 0->0, +1->1, -1->2."""
    if t == 0:
        return 0
    if t == 1:
        return 1
    if t == -1:
        return 2
    raise ValueError(f"Invalid trit value: {t}")


def pack_trits4(p: tuple[int, int, int, int]) -> int:
    """Pack 4 trits into an 8-bit integer (2 bits per trit, LSB first)."""
    return pack_trit(p[0]) | (pack_trit(p[1]) << 2) | (pack_trit(p[2]) << 4) | (pack_trit(p[3]) << 6)


def walsh4(v: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """4-point Walsh-Hadamard butterfly (add/sub only). walsh4(walsh4(v)) == 4*v."""
    a, b, c, d = v
    a1 = a + b
    b1 = a - b
    c1 = c + d
    d1 = c - d
    return (a1 + c1, b1 + d1, a1 - c1, b1 - d1)


def count_sectors(vectors: Iterable[tuple[int, int, int, int]]) -> dict[Sector, int]:
    """Count occurrences of each sector across an iterable of 4-trit vectors."""
    counts = {Sector.ELLIPTIC: 0, Sector.PARABOLIC: 0, Sector.HYPERBOLIC: 0}
    for v in vectors:
        counts[classify_sector(v)] += 1
    return counts
