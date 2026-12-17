"""Compile one bounded source unit with the installed NVRTC."""

import ctypes as c

P, B = c.c_void_p, c.c_char_p
ref = c.byref


def checked(lib, name, *args):
    status = getattr(lib, name)(*args)
    if status:
        raise RuntimeError(f"{name}: {status}")


def compile_kernel(lib, src, arch):
    handle, size = P(), c.c_size_t()
    checked(lib, "nvrtcCreateProgram", ref(handle), src, b"oz.cu", 0, None, None)
    try:
        options = (B * 2)(f"--gpu-architecture={arch}".encode(), b"--std=c++17")
        if lib.nvrtcCompileProgram(handle, 2, options):
            checked(lib, "nvrtcGetProgramLogSize", handle, ref(size))
            log = c.create_string_buffer(size.value)
            checked(lib, "nvrtcGetProgramLog", handle, log)
            raise RuntimeError(log.value.decode())
        checked(lib, "nvrtcGetCUBINSize", handle, ref(size))
        result = c.create_string_buffer(size.value)
        checked(lib, "nvrtcGetCUBIN", handle, result)
        return result
    finally:
        checked(lib, "nvrtcDestroyProgram", ref(handle))
