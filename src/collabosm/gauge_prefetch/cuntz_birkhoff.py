"""Bidirectional U_T / L_T expert transition, Cuntz defect Delta_T, and Birkhoff 16*B_4 >> 4 contraction."""

from __future__ import annotations

from collections.abc import Sequence


def birkhoff_contract_4(v: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Apply exact Birkhoff contraction: (16 * B_4 * v) >> 4, where 16*B_4 = 12*I_4 + J_4.

    Fixes uniform (c, c, c, c) and contracts the 3D zero-sum hyperplane by exact 3/4.
    """
    s = v[0] + v[1] + v[2] + v[3]
    return (
        (12 * v[0] + s) >> 4,
        (12 * v[1] + s) >> 4,
        (12 * v[2] + s) >> 4,
        (12 * v[3] + s) >> 4,
    )


def mat_vec(mat: Sequence[Sequence[int]], vec: Sequence[int]) -> list[int]:
    """Integer matrix-vector product."""
    return [sum(m * x for m, x in zip(row, vec, strict=True)) for row in mat]


def mat_mul(a: Sequence[Sequence[int]], b: Sequence[Sequence[int]]) -> list[list[int]]:
    """Integer matrix-matrix product."""
    rows = len(a)
    cols = len(b[0]) if b else 0
    inner = len(b)
    return [[sum(a[i][k] * b[k][j] for k in range(inner)) for j in range(cols)] for i in range(rows)]


def cuntz_defect_matrix(
    u_t: Sequence[Sequence[int]],
    l_t: Sequence[Sequence[int]],
    d: int,
) -> list[list[int]]:
    """Compute Cuntz defect projector Delta_T = d * I - U_T @ L_T."""
    n = len(u_t)
    ul = mat_mul(u_t, l_t)
    return [[(d if i == j else 0) - ul[i][j] for j in range(n)] for i in range(n)]


def apply_cuntz_defect(
    u_t: Sequence[Sequence[int]],
    l_t: Sequence[Sequence[int]],
    d: int,
    vec: Sequence[int],
) -> list[int]:
    """Compute (d * I - U_T @ L_T) * vec."""
    l_vec = mat_vec(l_t, vec)
    ul_vec = mat_vec(u_t, l_vec)
    return [d * v - uv for v, uv in zip(vec, ul_vec, strict=True)]
