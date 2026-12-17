"""Local verification for Zero-Float Systolic Qwenputer-Norma9 module."""

import numpy as np

from collabosm.qwenputer_norma9 import (
    Norma9Compiler,
    Qwen4DeltaNetConfig,
)


def gdn_ram_step_ref(
    S: np.ndarray,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    alpha: int,
    beta: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact int64 reference for Gated DeltaNet RAM step."""
    H, K, V = S.shape
    S_new = np.zeros_like(S, dtype=np.int32)
    out = np.zeros((H, V), dtype=np.int32)
    for h in range(H):
        sk = S[h].astype(np.int64).T @ k[h].astype(np.int64)
        delta = v[h].astype(np.int64) - sk
        s_h_new = alpha * S[h].astype(np.int64) + beta * np.outer(k[h].astype(np.int64), delta)
        S_new[h] = s_h_new.astype(np.int32)
        out[h] = (q[h].astype(np.int64) @ s_h_new).astype(np.int32)
    return S_new, out


def systolic_carry_scan_ref(A: np.ndarray, B: np.ndarray, limb_bits: int = 16) -> np.ndarray:
    """Exact int32 reference for parallel-prefix carry-scan addition."""
    base = 1 << limb_bits
    mask = base - 1
    N = len(A)
    C = np.zeros(N, dtype=np.int32)
    carry = 0
    for i in range(N):
        s = int(A[i]) + int(B[i]) + carry
        C[i] = s & mask
        carry = s >> limb_bits
    return C


def test_gdn_ram_write_and_read():
    cfg = Qwen4DeltaNetConfig(num_v_heads=4, head_k_dim=8, head_v_dim=8)
    S = np.zeros((cfg.num_v_heads, cfg.head_k_dim, cfg.head_v_dim), dtype=np.int32)

    # Write row 3 of head 1 with v_val
    k = np.zeros((cfg.num_v_heads, cfg.head_k_dim), dtype=np.int32)
    q = np.zeros((cfg.num_v_heads, cfg.head_k_dim), dtype=np.int32)
    v = np.zeros((cfg.num_v_heads, cfg.head_v_dim), dtype=np.int32)

    k[1, 3] = 1
    q[1, 3] = 1
    v[1] = np.array([10, -20, 30, -40, 50, -60, 70, -80], dtype=np.int32)

    S, out = gdn_ram_step_ref(S, q, k, v, alpha=1, beta=1)
    assert np.array_equal(out[1], v[1])
    assert np.array_equal(S[1, 3], v[1])


def test_systolic_carry_scan_bignum():
    # Test 64-bit / 4-limb addition in base 2^16
    a_val = 1234567890123456789
    b_val = 9876543210987654321
    expected = a_val + b_val

    def to_limbs(val: int, n: int = 8) -> list[int]:
        return [(val >> (16 * i)) & 0xFFFF for i in range(n)]

    A = np.array(to_limbs(a_val), dtype=np.int32)
    B = np.array(to_limbs(b_val), dtype=np.int32)
    C = systolic_carry_scan_ref(A, B, limb_bits=16)

    reconstructed = sum(int(C[i]) << (16 * i) for i in range(len(C)))
    assert reconstructed == expected


def test_compiler_and_ternary_gates():
    compiler = Norma9Compiler()
    prog = compiler.compile_bignum_add([0xFFFF, 0x0001], [0x0001, 0x0000])
    assert prog.opcodes.dtype == np.int32
    assert prog.ram_init.dtype == np.int32

    x = np.arange(compiler.config.head_v_dim, dtype=np.int32)
    assert np.array_equal(prog.ternary_gates["compute_pass"].matvec_int32(x), x)
    assert np.array_equal(prog.ternary_gates["compute_neg"].matvec_int32(x), -x)
    assert np.array_equal(prog.ternary_gates["residual_isolate"].matvec_int32(x), np.zeros_like(x))
