"""Integer reference for the rotated K8V5 payload from Basalt-Ada 06fd7ec.

The stored half fields are binary encodings. All computation here is
integer, including directed rounding of exp and division. No libm calls.
"""

from __future__ import annotations

from collections.abc import Iterable
from itertools import islice
from struct import Struct

_KEY = Struct("<H32b")
_VALUE = Struct("<HHI16B")
Q24 = 1 << 24
SCALE = Q24 * 64 * 16  # signed Q6 query, Q24 keys, sqrt(256)


def half_q24(word: int) -> int:
    """Return the exact multiple of 2^-24 represented by a finite binary16."""
    if not 0 <= word < 65536:
        raise ValueError("binary16 word outside 16 bits")
    exponent = word >> 10 & 31
    mantissa = word & 1023
    if exponent == 31:
        raise ValueError("non-finite scale or intercept")
    n = ((1024 + mantissa) << (exponent - 1)) if exponent else mantissa
    return -n if word & 32768 else n


def decode_head(keys: bytes, values: bytes) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """One rotated head. Width 256. Q8_0 and Q5_1, both returned in Q24."""
    if len(keys) != 272 or len(values) != 192:
        raise ValueError("one K8V5 head requires 272 K bytes and 192 V bytes")
    k, v = [], []
    for i in range(8):
        d, *codes = _KEY.unpack_from(keys, i * 34)
        step = half_q24(d)
        k.extend(step * code for code in codes)
        d, m, high, *low = _VALUE.unpack_from(values, i * 24)
        step, base = half_q24(d), half_q24(m)
        for j in range(32):
            code = ((low[j & 15] >> ((j >> 4) * 4)) & 15) | (((high >> j) & 1) << 4)
            v.append(base + step * code)
    return tuple(k), tuple(v)


def bounds(diff: int, scale: int, bits: int) -> tuple[int, int]:
    """Enclose 2^bits exp(-diff/scale) by directed integer operations."""
    if diff < 0 or scale < 1 or not 1 <= bits <= 1024:
        raise ValueError("invalid exponent arguments")
    if not diff:
        return 1 << bits, 1 << bits
    if diff >= bits * scale:
        return 0, 1  # e > 2
    # (1-x/m)^m <= exp(-x) <= (1+x/m)^(-m). Repeated squaring
    # amplifies initial error, so retain the extra bits until the end.
    shifts = bits + 2 * bits.bit_length() + 3
    guard = shifts + 8
    one = 1 << (bits + guard)
    t = scale << shifts
    lo = (t - diff) * one // t
    hi = -(-(t * one) // (t + diff))
    for _ in range(shifts):
        lo = lo * lo // one
        hi = -(-(hi * hi) // one)
    return lo >> guard, -((-hi) >> guard)


def nearest(n: int, d: int) -> int:
    q, r = divmod(n, d)
    return q + int(2 * r > d or (2 * r == d and q & 1))


def interval_read(
    rows: list[tuple[int, tuple[int, ...]]], scale: int, bits: int
) -> tuple[tuple[int, int], ...]:
    """Input (score numerator, value vector). Bound each rounded answer."""
    if not rows or scale <= 0 or not rows[0][1]:
        raise ValueError("nonempty rows and a positive scale required")
    largest = max(s for s, _ in rows)
    lo = [0] * len(rows[0][1])
    hi = [0] * len(lo)
    lower = upper = 0
    for s, v in rows:
        if len(v) != len(lo):
            raise ValueError("mixed vector widths")
        a, b = bounds(largest - s, scale, bits)
        lower += a
        upper += b
        for j, t in enumerate(v):
            lo[j] += (a if t >= 0 else b) * t
            hi[j] += (b if t >= 0 else a) * t
    return tuple(
        (nearest(lower_bound, lower if lower_bound < 0 else upper), nearest(h, upper if h < 0 else lower))
        for lower_bound, h in zip(lo, hi, strict=True)
    )


def certified_read(
    rows: list[tuple[int, tuple[int, ...]]], scale: int, levels: tuple[int, ...] = (40, 64, 96, 144)
) -> tuple[tuple[int, ...], int]:
    """Return certified nearest-even components. Refuse an ambiguous last bit."""
    for bits in levels:
        intervals = interval_read(rows, scale, bits)
        if all(lower_bound == h for lower_bound, h in intervals):
            return tuple(lower_bound for lower_bound, _ in intervals), bits
    raise ArithmeticError("insufficient precision for unique rounding")


def score_head(query: tuple[int, ...], keys: bytes) -> int:
    """Use eight inner integer products before applying the stored scales."""
    if len(keys) != 272 or len(query) != 256:
        raise ValueError("invalid rotated head")
    total = 0
    for i in range(8):
        d, *k = _KEY.unpack_from(keys, 34 * i)
        total += half_q24(d) * sum(query[i * 32 + j] * t for j, t in enumerate(k))
    return total


def probe_heads(rows: Iterable[tuple[bytes, bytes]]) -> dict:
    """Aggregate diagnostics only. Each group gets a fixed synthetic Q6 query."""
    it = iter(rows)
    q = tuple(((j * 83 + j * j * 7 + 37) % 127) - 63 for j in range(256))
    checked = certified = windows = max_key = max_val = max_score = nonzero = 0
    precision = {}
    while batch := list(islice(it, 128)):
        scored = []
        for keys, values in batch:
            k, v = decode_head(keys, values)
            score = score_head(q, keys)
            if score != sum(a * b for a, b in zip(q, k, strict=True)):
                raise ArithmeticError("direct and blocked scores differ")
            max_key = max(max_key, max(map(abs, k)))
            max_val = max(max_val, max(map(abs, v)))
            max_score = max(max_score, abs(score))
            nonzero += int(any(k) and any(v))
            checked += 1
            scored.append((score, v))
        read, bits = certified_read(scored, SCALE)
        precision[bits] = precision.get(bits, 0) + 1
        windows += 1
        certified += len(read)
    if not checked:
        raise ValueError("empty K8V5 sample")
    return dict(
        rows=checked,
        bytes=464 * checked,
        components=checked * 512,
        nonzero_heads=nonzero,
        direct_score_disagreements=0,
        query="synthetic-rotated-Q6",
        windows_at_most_128=windows,
        certified_q24_components=certified,
        precision_histogram=precision,
        max_abs_bits=[x.bit_length() for x in (max_key, max_val, max_score)],
    )
