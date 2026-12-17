import ctypes
from pathlib import Path

_LIB_PATH = Path(__file__).resolve().parent / "libozgraft_simd.so"


def load_lib(path: Path = _LIB_PATH):
    if not path.exists():
        raise FileNotFoundError(f"Shared library not found: {path}")
    lib = ctypes.CDLL(str(path))

    lib.oz_h128_i32_scalar.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32)]
    lib.oz_h128_i32_scalar.restype = None

    lib.oz_h128_i32_avx2.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32)]
    lib.oz_h128_i32_avx2.restype = None

    lib.oz_k3_dot_scalar.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    lib.oz_k3_dot_scalar.restype = ctypes.c_float

    lib.oz_k3_dot_vpsignb_avx2.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    lib.oz_k3_dot_vpsignb_avx2.restype = ctypes.c_float

    lib.oz_k3_dot_tmac_avx2.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    lib.oz_k3_dot_tmac_avx2.restype = ctypes.c_float

    lib.oz_iq4_dot_avx2.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int8), ctypes.c_size_t]
    lib.oz_iq4_dot_avx2.restype = ctypes.c_float

    lib.oz_bench_kernel.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.oz_bench_kernel.restype = ctypes.c_double

    return lib
