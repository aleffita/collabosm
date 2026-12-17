"""NumPy is optional for the mathematical oracle, never installed by the gateway."""

from fractions import Fraction
from itertools import product

import pytest

np = pytest.importorskip("numpy")
exact = pytest.importorskip("collabosm.oz_h32.exact")


def test_half_words():
    words = np.arange(65536, dtype=np.uint16)
    finite = words[(words & 31744) != 31744]
    assert np.array_equal(exact.half_units(finite), finite.view(np.float16).astype(np.float64) * 2**24)
    with pytest.raises(ValueError):
        exact.half_units(words)


def test_roundtrip_and_guard():
    rng = np.random.default_rng(72136)
    weights = rng.integers(-5000, 5000, (7, 128), dtype=np.int64)
    weights[0] = 0
    assert np.array_equal(exact.walsh(exact.walsh(weights)), 32 * weights)
    for k in (2, 3):
        levels, peak = exact.quantize(weights, k)
        m = (3**k - 1) // 2
        for row, scale, result in zip(exact.walsh(weights), peak, levels, strict=True):
            expected = [
                min(m, max(-m, round(Fraction(10 * m * int(y), max(1, 9 * int(scale)))))) for y in row
            ]
            assert np.array_equal(result, expected)
    weights[1, 0] = 2**51
    with pytest.raises(OverflowError):
        exact.quantize(weights, 3)


def test_small_exact_optimum():
    for u in product(range(-2, 3), repeat=3):
        q, scale = exact.optimal(u, 2)
        error = sum((a - b * scale) ** 2 for a, b in zip(u, q, strict=True))
        for p in product(range(-2, 3), repeat=3):
            c = sum(a * b for a, b in zip(u, p, strict=True))
            d = sum(v * v for v in p)
            assert error <= sum(v * v for v in u) - Fraction(c * c, max(1, d))


def test_tag_recovery_and_signed_bounds():
    rng = np.random.default_rng(1337)
    weights = rng.integers(-13, 14, (2048, 32), dtype=np.int64)
    weights[:2] = np.array([13, -13])[:, None]
    for row in range(32):
        weights[row + 2] = [13 * (-1) ** ((i & row).bit_count()) for i in range(32)]
    z = exact.walsh(weights)
    top = z.max(axis=1)
    tag = 2 * (np.maximum(0, top) >> 6) + (top & 1)
    offset = 64 * ((tag >> 1) - 3) + (tag & 1)
    q = (z - offset[:, None]) // 2
    assert q.min() >= -128 and q.max() <= 127
    assert np.array_equal(2 * q + offset[:, None], z)
    assert not ((q[:, :4] ^ q[:, 4:8] ^ q[:, 8:12] ^ q[:, 12:16]) & 1).any()
    for code in range(14):
        word = (code * 0x00204081) & 0x01010101
        assert ((word * 0x01020408) >> 24) & 255 == code


def test_variable_q8_alignment_and_bound():
    raw = np.array([[0, 0x3400, 0x3A00, 0x4000], [0, 0, 0, 0]], dtype=np.uint16)
    aligned, unit = exact.align_q8(raw)
    assert aligned.tolist() == [[0, 1, 3, 8], [0, 0, 0, 0]]
    assert unit.tolist() == [2**22, 1]
    assert exact.matrix_bound(np.array([7]), aligned, 128) == 7 * 8 * 4 * 265408 * 9
    with pytest.raises(OverflowError):
        exact.matrix_bound(np.array([2**60]), aligned, 128)


@pytest.mark.parametrize("m", [1, 2, 4, 5, 13])
def test_shifted_sort_matches_fraction_oracle(m):
    rng = np.random.default_rng(873)
    for u in [[0] * 6, [0, 1, -1, 3, 5, -3, 2**80, 2**80 + 1], rng.integers(-5000, 5000, 128).tolist()]:
        events = sorted(
            (Fraction(2 * j + 1, 2 * abs(v)), i, 2 * j + 1) for i, v in enumerate(u) if v for j in range(m)
        )
        q = [0] * len(u)
        score = c = d = 0
        best = q.copy(), Fraction(0)
        for _, i, cost in events:
            q[i] += 1 if u[i] > 0 else -1
            c += abs(u[i])
            d += cost
            if Fraction(c * c, d) > score:
                score = Fraction(c * c, d)
                best = q.copy(), Fraction(c, d)
        assert exact.optimal(u, m) == best
        assert exact.refit(u, best[0]) == best[1]


def test_same_abi_optimum():
    for u in product(range(-3, 4), repeat=3):
        for limit in (0, 1, 2, 5):
            q, peak = exact.optimal(u, 2, peak_limit=limit)
            error = sum((20 * a - 9 * b * peak) ** 2 for a, b in zip(u, q, strict=True))
            expected = min(
                sum(min((20 * a - 9 * b * k) ** 2 for b in range(-2, 3)) for a in u) for k in range(limit + 1)
            )
            assert error == expected


def test_grid_library(tmp_path):
    import shutil
    import subprocess
    from pathlib import Path

    from collabosm.oz_h32.grid import Grid

    if not shutil.which("g++"):
        pytest.skip("g++ not installed")
    library = tmp_path / "grid.so"
    subprocess.run(
        [
            "g++",
            "-O2",
            "-std=c++17",
            "-shared",
            "-fPIC",
            str(Path(exact.__file__).with_name("grid.cpp")),
            "-o",
            str(library),
        ],
        check=True,
    )
    pack = Grid(library)
    w = np.random.default_rng(4544).integers(-100000, 100000, (64, 128), dtype=np.int64)
    w[0] = 0
    w[1] = -1
    w[2] = 2**35
    for k in (2, 3):
        q, peak = pack(w, k)
        for row, words, gain in zip(exact.walsh(w), q, peak, strict=True):
            y, p = exact.optimal(row, (3**k - 1) // 2, peak_limit=max(abs(row)))
            assert p == gain and np.array_equal(words, y)
    outside = Grid(library, headroom=True)
    limit = (2**63 - 1) // (9 * 64 * 265408)
    # A single impulse gives nonzero Walsh coefficients of magnitude 90.
    # For exact reconstruction 9*q*gain = 10*m*90 with |q| <= m, so gain >= 100.
    # Random tiles alone need not exercise headroom for both K2 and K3.
    tiles = np.vstack((np.zeros((1, 128), dtype=np.int64), w[3:]))
    tiles[0, 0] = 90
    for k in (2, 3):
        q, peak = outside(tiles, k)
        assert peak[0] >= 100
        for row, words, gain in zip(exact.walsh(tiles), q, peak, strict=True):
            y, p = exact.optimal(row, (3**k - 1) // 2, peak_limit=limit)
            assert p == gain and np.array_equal(words, y)
    with pytest.raises(OverflowError):
        outside(w, k)
    with pytest.raises(OverflowError):
        pack(np.full_like(w, 2**36), 3)


def test_sharp_bounds():
    signs = [1 - 2 * ((mask >> i) & 1) for mask in (15, 854) for i in range(16)]
    for m, bound in [(4, 81664), (13, 265408)]:
        z = exact.walsh(np.array(signs, np.int64) * m)
        assert np.abs(z).sum() == 160 * m
        assert z @ np.where(z > 0, 127, -128) == bound


def test_integer_float_boundary():
    from collabosm.oz_h32.wire import activation, float_word

    rng = np.random.default_rng(209)
    for i in range(14):
        original = (rng.uniform(-1, 1, 2048) * (2 ** (i - 7))).astype(np.float32)
        q, shift = activation(original.tobytes())
        assert np.array_equal(q[0], np.clip(np.rint(original * 2**shift), -128, 127))
    for n, d in [
        (0, 1),
        (2**24 + 1, 2**24),
        (2**24 + 3, 2**24),
        (-1, 2**149),
        (1, 2**150),
        (1, 2**126),
        (1, 2**127),
        (2**24 - 1, 2**150),
        (-1234, 5678),
    ]:
        assert float_word(n, d) == np.float32(n / d).view(np.uint32)
    with pytest.raises(OverflowError):
        activation(np.full(2048, np.inf, np.float32).tobytes())
    with pytest.raises(OverflowError):
        float_word(2**128, 1)
