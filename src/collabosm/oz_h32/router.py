"""Certification of read-only prefetch addresses for an affine integer router."""

from operator import index


def stable_routes(weights, bias, low, high, k, errors=None):
    """Return a certified top-k *set* (sorted ids) or None.

    Bounds and score errors must come from the caller's application. With exact
    scores this is complete on integer boxes. Ties go to the smaller index.
    """
    low, high = tuple(map(index, low)), tuple(map(index, high))
    if not low or len(low) != len(high) or any(floor > h for floor, h in zip(low, high, strict=True)):
        raise ValueError("bad activation bounds")
    b = tuple(map(index, bias))
    err = tuple(map(index, errors)) if errors is not None else (0,) * len(b)
    w = [tuple(map(index, row)) for row in weights]
    n = len(b)
    if (
        len(w) != n
        or len(err) != n
        or not 1 <= k <= n
        or any(e < 0 for e in err)
        or any(len(row) != len(low) for row in w)
    ):
        raise ValueError("bad router dimensions")
    start = []
    bounds = []
    for i, row in enumerate(w):
        v = lo = hi = b[i]
        for a, floor, h in zip(row, low, high, strict=True):
            v += a * floor
            lo += min(a * floor, a * h)
            hi += max(a * floor, a * h)
        start.append(v)
        bounds.append((lo - err[i], hi + err[i]))
    chosen = set(sorted(range(n), key=lambda i: (-start[i], i))[:k])
    for i in chosen:
        for j in range(n):
            if j in chosen:
                continue
            need = int(i > j)
            if bounds[i][0] - bounds[j][1] >= need:
                continue
            margin = b[i] - b[j] - err[i] - err[j]
            for a, c, floor, h in zip(w[i], w[j], low, high, strict=True):
                margin += min((a - c) * floor, (a - c) * h)
            if margin < need:
                return None
    return tuple(sorted(chosen))
