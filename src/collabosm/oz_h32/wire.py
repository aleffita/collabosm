"""IEEE words at the Basalt ABI boundary, handled solely by integer operations."""

import numpy as np


def activation(payload: bytes):
    """Signed Q8, unit 2^-shift, nearest-even with saturation of the upper edge."""
    b = np.frombuffer(payload, dtype="<u4").astype(np.int64)
    if len(b) != 2048:
        raise ValueError("bad activation width")
    e = (b >> 23) & 255
    largest = int(e.max())
    if largest > 133:
        raise OverflowError("nonfinite or wide activation")
    shift = min(30, 133 - largest)
    m = (b & 0x7FFFFF) + ((e != 0).astype(np.int64) << 23)
    r = np.minimum(31, 150 - np.maximum(e, 1) - shift)
    q = m >> r
    rem = m - (q << r)
    half = 1 << (r - 1)
    q += (rem > half) | ((rem == half) & ((q & 1) != 0))
    return np.clip(np.where(b >> 31, -q, q), -128, 127).astype(np.int8).reshape(1, -1), shift


def float_word(n: int, d: int) -> int:
    """Correct round to binary32, ties to even, for a finite bounded rational."""
    if d <= 0:
        raise ValueError("non-positive denominator")
    if not n:
        return 0
    sign = int(n < 0) << 31
    n = abs(n)
    e = n.bit_length() - d.bit_length()
    if (n << max(0, -e)) < (d << max(0, e)):
        e -= 1
    shift = 23 - max(-126, e)
    a, b = n << max(0, shift), d << max(0, -shift)
    q, r = divmod(a, b)
    q += 2 * r > b or (2 * r == b and q & 1)
    word = (max(0, e + 126) << 23) + q
    if word >= 0x7F800000:
        raise OverflowError("non-finite result")
    return sign | word


def output(result, unit, denominator):
    if len(result) != 2048:
        raise ValueError("bad projection width")
    return np.array([float_word(int(n) * int(unit), denominator) for n in result], dtype="<u4").tobytes()
