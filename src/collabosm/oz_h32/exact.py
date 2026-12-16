"""Integer oracle for Mix33G expert blocks. Optional NumPy dependency, no FP intermediates."""

from fractions import Fraction

import numpy as np


def half_units(raw):
    """All finite half words in units of 2^-24."""
    bits = raw.astype(np.int64)
    e = (bits >> 10) & 31
    if (e == 31).any():
        raise ValueError("nonfinite half")
    m = (bits & 1023) + 1024 * (e != 0)
    return np.where(bits >> 15, -m, m) << np.maximum(0, e - 1)


def decode(raw: bytes, kind: int):
    """Read IQ4_XS, Q4_K and Q5_K directly; retain the common half unit."""
    width = {23: 136, 12: 144, 13: 176}[kind]
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, width).astype(np.int64)
    d = half_units(b[:, 0] + 256 * b[:, 1])
    if kind == 23:
        lookup = np.array(
            [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.int64
        )
        hi = (b[:, 2] + 256 * b[:, 3])[:, None] >> (2 * np.arange(8))
        lo = b[:, 4:8, None] >> np.array([0, 4])
        scales = ((lo.reshape(-1, 8) & 15) + 16 * (hi & 3) - 32) * d[:, None]
        codes = (b[:, 8:].reshape(-1, 8, 1, 16) >> np.array([0, 4])[:, None]) & 15
        return (lookup[codes.reshape(-1, 8, 32)] * scales[:, :, None]).reshape(-1, 128)
    m = half_units(b[:, 2] + 256 * b[:, 3])
    u, v, z = b[:, 4:8], b[:, 8:12], b[:, 12:16]
    sc = np.concatenate((u & 63, (z & 15) + 16 * (u >> 6)), axis=1) * d[:, None]
    mn = np.concatenate((v & 63, (z >> 4) + 16 * (v >> 6)), axis=1) * m[:, None]
    codes = ((b[:, -128:].reshape(-1, 4, 1, 32) >> np.array([0, 4])[:, None]) & 15).reshape(-1, 8, 32)
    if kind == 13:
        codes += 16 * ((b[:, 16:48][:, None, :] >> np.arange(8)[:, None]) & 1)
    return (codes * sc[:, :, None] - mn[:, :, None]).reshape(-1, 128)


def walsh(x):
    y = x.astype(np.int64, copy=True).reshape(-1, 32)
    for d in (1, 2, 4, 8, 16):
        view = y.reshape(-1, 2, d)
        a, b = view[:, 0].copy(), view[:, 1].copy()
        view[:, 0] = a + b
        view[:, 1] = a - b
    return y.reshape(x.shape)


def quantize(w, k):
    if k not in (2, 3) or w.dtype != np.int64 or w.shape[1:] != (128,):
        raise ValueError("expected int64 tiles and K2 or K3")
    m = (3**k - 1) // 2
    if (w > 2**50).any() or (w < -(2**50)).any():
        raise OverflowError("wide lowering required")
    u = walsh(w)
    peak = abs(u).max(axis=1, keepdims=True)
    num = abs(u) * (10 * m)
    den = np.maximum(1, 9 * peak)
    q, r = np.divmod(num, den)
    q += (2 * r > den) | ((2 * r == den) & ((q & 1) == 1))
    return (np.sign(u) * np.minimum(q, m)).astype(np.int8), peak[:, 0]


def optimal(u, m, *, peak_limit=None):
    """Exact least squares. Distinct |u|/odd differ by >= 1/(2*m-1)^2."""
    if not 1 <= m <= 13:
        raise ValueError("only 1..13 supported")
    values = [int(v) for v in u]
    shift = 6 if m <= 4 else 10
    events = sorted(
        (-((abs(v) << shift) // odd), i, odd) for i, v in enumerate(values) if v for odd in range(1, 2 * m, 2)
    )
    c = d = best_c = cut = 0
    best_d = 1
    if peak_limit is not None:
        peak_limit = int(peak_limit)
        if peak_limit < 0:
            raise ValueError("negative peak")
    gain = score = 0
    for n, (key, i, cost) in enumerate(events, 1):
        c += abs(values[i])
        d += cost
        # At tied |u|/odd the objective is convex along D; either endpoint suffices.
        if n < len(events) and events[n][0] == key:
            continue
        if peak_limit is not None:
            v = 10 * m * c
            if v * v <= 9 * d * score:
                continue
            k = min(peak_limit, (2 * v + 9 * d) // (18 * d))
            new_score = k * (2 * v - 9 * d * k)
            if new_score > score:
                gain, score, cut = k, new_score, n
            continue
        if c * c * best_d > best_c * best_c * d:
            best_c, best_d, cut = c, d, n
    q = [0] * len(values)
    for _, i, _ in events[:cut]:
        q[i] += 1 if values[i] > 0 else -1
    if peak_limit is not None:
        return q, gain
    return q, Fraction(best_c, best_d)


def refit(u, q):
    """Best exact gain without changing any level."""
    c = d = 0
    for v, b in zip(u, q, strict=True):
        c += int(v) * int(b)
        d += int(b) ** 2
    return Fraction(c, max(1, d))


def align_q8(scales):
    """Express every half activation scale as a signed integer times one common unit per request."""
    values = half_units(scales)
    if values.ndim != 2 or not values.shape[1]:
        raise ValueError("empty scales")
    unit = np.maximum(1, np.gcd.reduce(np.abs(values), axis=1))
    return values // unit[:, None], unit


def matrix_bound(peak, aligned, width):
    """Return a sufficient worst-case numerator bound, calculated with wide Python ints."""
    if width <= 0 or width % 128 or aligned.shape[1] != width // 32 or peak.size % (width // 128):
        raise ValueError("bad matrix shape")
    if int(peak.min()) < 0:
        raise ValueError("negative peak")
    # Sharp K3 bound for every signed byte dot, also for all zero-masked subsets.
    # See WalshAccumulator.uniform and sharp_k3 in the companion Lean development.
    # Includes the raw peak*scale product even when q or x is identically zero.
    magnitude = max(1, abs(int(aligned.min())), abs(int(aligned.max())))
    bound = int(peak.max()) * magnitude * (width // 32) * 265408 * 9
    if bound >= 2**63:
        raise OverflowError("wide dot required")
    return bound
