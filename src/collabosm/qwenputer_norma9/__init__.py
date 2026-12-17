"""Zero-Float Systolic Qwenputer-Norma9 Neural Compute Module for Qwen4-35B-A3B."""

from .compiler import (
    CompiledProgram,
    Norma9Compiler,
    Qwen4DeltaNetConfig,
    TernaryWeightGate,
)

__all__ = [
    "Qwen4DeltaNetConfig",
    "TernaryWeightGate",
    "CompiledProgram",
    "Norma9Compiler",
]
