"""Zero-Float Weight Compiler for Qwenputer-Norma9 on Qwen4-35B-A3B Gated DeltaNet.

Compiles:
1. Ternary weight gates W in {-1, 0, +1} (int8 / 2-bit packed) with zero floats.
2. Norma9 lane/systolic programs & deterministic arithmetic into Gated DeltaNet
   RAM state (alpha, beta in {0, 1}, one-hot key/query addressing).
3. Mode-switching residual isolation masks (text vs compute).
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Qwen4DeltaNetConfig:
    """Exact Gated DeltaNet geometry for Qwen4-35B-A3B compute layers."""

    hidden_size: int = 2048
    num_k_heads: int = 16
    num_v_heads: int = 32
    head_k_dim: int = 128
    head_v_dim: int = 128
    num_compute_layers: int = 4
    limb_bits: int = 16  # Norma9 signed 16-bit limbs


@dataclass
class TernaryWeightGate:
    """Exact zero-float ternary weight matrix W in {-1, 0, +1}."""

    name: str
    weights: np.ndarray  # int8 array of shape (out_dim, in_dim) with values in {-1, 0, 1}

    def __post_init__(self) -> None:
        if self.weights.dtype != np.int8:
            self.weights = self.weights.astype(np.int8)
        unique = np.unique(self.weights)
        if not np.all(np.isin(unique, [-1, 0, 1])):
            raise ValueError(f"TernaryWeightGate {self.name} contains non-ternary values: {unique}")

    def matvec_int32(self, x: np.ndarray) -> np.ndarray:
        """Exact int32 matrix-vector product with zero floating-point ops."""
        return (self.weights.astype(np.int32) @ x.astype(np.int32)).astype(np.int32)


@dataclass
class CompiledProgram:
    """Compiled zero-float program ready for SM89 Gated DeltaNet execution."""

    config: Qwen4DeltaNetConfig
    opcodes: np.ndarray  # int32 [num_ops, 5] (Norma9 / RV32-style 5-tuple)
    ram_init: np.ndarray  # int32 [num_v_heads, head_k_dim, head_v_dim]
    ternary_gates: dict[str, TernaryWeightGate] = field(default_factory=dict)
    mode_mask: np.ndarray = field(default_factory=lambda: np.ones(1, dtype=np.int32))


# Norma9 / Qwenputer-Norma9 Opcodes (all integer, zero-float)
OP_HALT = 0
OP_LOAD_IMM = 1
OP_ADD = 2
OP_SUB = 3
OP_MUL = 4
OP_SYSTOLIC_CARRY_ADD = 5  # Parallel-prefix carry-scan multi-limb add
OP_GDN_WRITE = 6  # Gated DeltaNet RAM write: alpha=1, beta=1, one-hot key
OP_GDN_READ = 7  # Gated DeltaNet RAM read: one-hot query
OP_TERNARY_GATE = 8  # Exact {-1, 0, +1} residual gate
OP_LANE_EXCHANGE = 13  # Norma9 odd-lane reads preceding even-lane r0


class Norma9Compiler:
    """Compiles arithmetic & Norma9 lane programs into zero-float Gated DeltaNet weights."""

    def __init__(self, config: Qwen4DeltaNetConfig | None = None) -> None:
        self.config = config or Qwen4DeltaNetConfig()

    def compile_ternary_gates(self) -> dict[str, TernaryWeightGate]:
        """Build deterministic ternary {-1, 0, +1} mode-switching & routing gates."""
        d = self.config.head_v_dim
        # Identity / pass-through gate for compute mode
        w_compute = np.eye(d, dtype=np.int8)
        # Negation / sign-flip gate for subtraction / delta-rule complement
        w_neg = -np.eye(d, dtype=np.int8)
        # Zero / isolation gate for text residual isolation
        w_isolate = np.zeros((d, d), dtype=np.int8)
        return {
            "compute_pass": TernaryWeightGate("compute_pass", w_compute),
            "compute_neg": TernaryWeightGate("compute_neg", w_neg),
            "residual_isolate": TernaryWeightGate("residual_isolate", w_isolate),
        }

    def compile_bignum_add(self, a_limbs: list[int], b_limbs: list[int]) -> CompiledProgram:
        """Compile a multi-limb addition into Gated DeltaNet RAM + systolic carry-scan."""
        n = max(len(a_limbs), len(b_limbs))
        a = a_limbs + [0] * (n - len(a_limbs))
        b = b_limbs + [0] * (n - len(b_limbs))

        ram = np.zeros(
            (self.config.num_v_heads, self.config.head_k_dim, self.config.head_v_dim),
            dtype=np.int32,
        )
        # Store operand A in head 0, row 0; operand B in head 0, row 1
        for i in range(min(n, self.config.head_v_dim)):
            ram[0, 0, i] = a[i]
            ram[0, 1, i] = b[i]

        ops = np.array(
            [
                [OP_GDN_READ, 0, 0, 0, 0],  # Read row 0 (A) into lane buffer
                [OP_GDN_READ, 0, 1, 1, 0],  # Read row 1 (B) into lane buffer
                [OP_SYSTOLIC_CARRY_ADD, 0, 1, 2, n],  # Parallel-prefix carry-scan A + B -> row 2
                [OP_GDN_WRITE, 0, 2, 2, 0],  # Write result to Gated DeltaNet RAM row 2
                [OP_HALT, 0, 0, 0, 0],
            ],
            dtype=np.int32,
        )

        return CompiledProgram(
            config=self.config,
            opcodes=ops,
            ram_init=ram,
            ternary_gates=self.compile_ternary_gates(),
            mode_mask=np.ones(self.config.hidden_size, dtype=np.int32),
        )

    def compile_dot_product(self, x: list[int], y: list[int]) -> CompiledProgram:
        """Compile Norma9-style exact integer dot product."""
        n = min(len(x), len(y), self.config.head_v_dim)
        ram = np.zeros(
            (self.config.num_v_heads, self.config.head_k_dim, self.config.head_v_dim),
            dtype=np.int32,
        )
        for i in range(n):
            ram[0, 0, i] = x[i]
            ram[0, 1, i] = y[i]

        ops = np.array(
            [
                [OP_GDN_READ, 0, 0, 0, 0],
                [OP_GDN_READ, 0, 1, 1, 0],
                [OP_MUL, 0, 1, 2, n],
                [OP_GDN_WRITE, 0, 2, 2, 0],
                [OP_HALT, 0, 0, 0, 0],
            ],
            dtype=np.int32,
        )

        return CompiledProgram(
            config=self.config,
            opcodes=ops,
            ram_init=ram,
            ternary_gates=self.compile_ternary_gates(),
            mode_mask=np.ones(self.config.hidden_size, dtype=np.int32),
        )
