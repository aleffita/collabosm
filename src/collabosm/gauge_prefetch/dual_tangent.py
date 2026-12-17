"""Index-2 nilpotent epsilon-tangent (epsilon^2 = 0) dual-number lookahead."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DualInt:
    """Integer dual number val + epsilon * der with epsilon^2 = 0."""

    val: int
    der: int = 0

    def __add__(self, other: DualInt) -> DualInt:
        return DualInt(self.val + other.val, self.der + other.der)

    def __sub__(self, other: DualInt) -> DualInt:
        return DualInt(self.val - other.val, self.der - other.der)

    def __mul__(self, other: DualInt) -> DualInt:
        return DualInt(
            self.val * other.val,
            self.der * other.val + self.val * other.der,
        )


def project_lookahead_logits(
    h_dual: Sequence[DualInt],
    w_router: Sequence[Sequence[int]],
) -> list[DualInt]:
    """Project h_l + epsilon * delta_h_l onto W_router^(l+1, l+2).

    Returns dual logits (val = current-layer logit, der = lookahead tangent).
    """
    out: list[DualInt] = []
    for row in w_router:
        acc = DualInt(0, 0)
        for w, h in zip(row, h_dual, strict=True):
            acc = acc + DualInt(w * h.val, w * h.der)
        out.append(acc)
    return out


def top_k_experts(logits: Sequence[DualInt], k: int, lookahead_weight: int = 1) -> list[int]:
    """Select top-k expert indices using val + lookahead_weight * der."""
    scored = [(logit.val + lookahead_weight * logit.der, -idx, idx) for idx, logit in enumerate(logits)]
    scored.sort(reverse=True)
    return [idx for _, _, idx in scored[:k]]
