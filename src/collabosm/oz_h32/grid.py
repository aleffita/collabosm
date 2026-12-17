"""Optional offline integer peak fitting. Compile grid.cpp with a C++17 compiler supporting __int128."""

import ctypes
from pathlib import Path

import numpy as np

from .exact import walsh


class Grid:
    def __init__(self, library: Path, *, headroom=False):
        self.library = ctypes.CDLL(str(library.resolve()))
        self.headroom = headroom
        self.solve = self.library.oz_grid_headroom if headroom else self.library.oz_grid
        self.solve.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        self.solve.restype = ctypes.c_int

    def __call__(self, w, k):
        if k not in (2, 3) or w.dtype != np.int64 or w.shape[1:] != (128,) or not 0 < len(w) < 2**31:
            raise ValueError("expected int64 tiles and K2 or K3")
        if (w > 2**40).any() or (w < -(2**40)).any():
            raise OverflowError("wide lowering required")
        u = np.ascontiguousarray(walsh(w))
        q = np.empty(w.shape, dtype=np.int8)
        peak = np.empty(len(w), dtype=np.int64)
        status = self.solve(u.ctypes.data, len(w), (3**k - 1) // 2, q.ctypes.data, peak.ctypes.data)
        if status:
            raise OverflowError("wide grid solver required")
        return q, peak
