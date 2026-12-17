"""NVRTC replay of recovered Fmt and Split fragments, with and without H32 lowering."""

import ctypes as c
import hashlib
import json
import os
import sys
from pathlib import Path

from check_oz_h32 import B, Int, L, P, U, checked, compile_kernel, fixture, ref

from collabosm.oz_h32 import lower_formats

PRELUDE = """
using int32_t=int;
using uint32_t=unsigned;
using int8_t=signed char;
using uint8_t=unsigned char;
struct block_q8_1 { unsigned ds; int8_t qs[32]; };
__device__ unsigned __low2half(unsigned x) { return x & 65535; }
__device__ float __half2float(unsigned x) {
    float result;
    asm("cvt.f32.f16 %0, %1;" : "=f"(result) : "h"((unsigned short)x));
    return result;
}
template<int> struct Fmt;
template<int> struct Split;
template<int> inline constexpr bool kSplit=false;
"""
BODY = """
template<int Type> __device__ void check(const uint8_t* w,const block_q8_1* x,unsigned* out) {
    int i=threadIdx.x, q=i%4;
    const block_q8_1* y=x+(i-q);
    out[2*i]=__float_as_uint(Fmt<Type>::dot(w,y,i/4,q));
    auto t=Split<Type>::load(w,i/4,q);
    out[2*i+1]=__float_as_uint(Split<Type>::apply(t,y,q));
}
extern "C" __global__ void k2(const uint8_t* w,const block_q8_1* x,unsigned* out){check<48>(w,x,out);}
extern "C" __global__ void k3(const uint8_t* w,const block_q8_1* x,unsigned* out){check<49>(w,x,out);}
"""


def run(driver, cubin):
    ctx, mod = P(), P()
    checked(driver, "cuCtxCreate_v2", ref(ctx), U(0), Int(0))
    try:
        checked(driver, "cuModuleLoadData", ref(mod), c.cast(cubin, P))
        outputs = []
        for k in (2, 3):
            w, x, _, _ = fixture(k, 1)
            weights = bytearray(w)
            for i in range(9):
                pos = i * (4 + k * 32)
                weights[pos : pos + 4] = (0x3B800000 + 521 * i).to_bytes(4, "little")
            acts = b"".join(
                (0x2800 + i).to_bytes(4, "little") + x[32 * (i % 12) : 32 * (i % 12) + 32] for i in range(36)
            )
            ptrs = []
            for blob in (bytes(weights), acts, bytes(36 * 8)):
                ptr = L()
                checked(driver, "cuMemAlloc_v2", ref(ptr), L(len(blob)))
                checked(driver, "cuMemcpyHtoD_v2", ptr, B(blob), L(len(blob)))
                ptrs.append(ptr)
            params = (P * 3)(*(c.addressof(ptr) for ptr in ptrs))
            fn = P()
            checked(driver, "cuModuleGetFunction", ref(fn), mod, f"k{k}".encode())
            checked(driver, "cuLaunchKernel", fn, 1, 1, 1, 36, 1, 1, 0, None, params, None)
            buf = (U * 72)()
            checked(driver, "cuMemcpyDtoH_v2", buf, ptrs[-1], L(c.sizeof(buf)))
            if list(buf[::2]) != list(buf[1::2]) or len(set(buf)) < 20:
                raise RuntimeError("inconsistent Fmt/Split")
            outputs.extend(buf)
        return outputs
    finally:
        checked(driver, "cuCtxDestroy_v2", ctx)


def main(cuda):
    folder = cuda / "bin"
    if os.name == "nt":
        os.add_dll_directory(str(folder))
        nv = c.CDLL(str(next(folder.glob("nvrtc64_*_0.dll"))))
    else:
        nv = c.CDLL(str(cuda / "lib64/libnvrtc.so"))
    driver = c.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
    checked(driver, "cuInit", 0)
    major, minor = Int(), Int()
    checked(driver, "cuDeviceComputeCapability", ref(major), ref(minor), 0)
    native = f"sm_{major.value}{minor.value}"
    source = (Path(__file__).resolve().parents[1] / "tests/fixtures/oz_h32/formats.cuh").read_text()
    lowered = lower_formats(source, "_H32_NP reshape(-1, 32)")
    results = []
    record = {"device_arch": native}
    for tag, fragment in (("reference", source), ("mixed", lowered)):
        src = (PRELUDE + fragment + BODY).encode()
        hashes = {"source": hashlib.sha256(src).hexdigest()}
        for arch in sorted({native, "sm_89"}):
            cubin = compile_kernel(nv, src, arch)
            hashes[arch] = hashlib.sha256(cubin.raw).hexdigest()
            if native == arch:
                results.append(run(driver, cubin))
        record[tag] = hashes
    if results[0] != results[1]:
        raise RuntimeError("nonidentical output")
    record["bitwise_matches"] = len(results[0])
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
