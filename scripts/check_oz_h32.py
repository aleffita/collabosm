"""Tiny NVRTC differential test. No checkpoint, model server or third-party Python packages."""

import argparse
import ctypes as c
import hashlib
import json
import os
import random
import re
import struct
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src/collabosm/oz_h32"
Int, P, U, L, B = c.c_int, c.c_void_p, c.c_uint, c.c_uint64, c.c_char_p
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


def fixture(k, batch, blocks=3, rows=3):
    rng = random.Random(43 + k + batch)
    x = [rng.randrange(-128, 128) for _ in range(blocks * 128 * batch)]
    x[: 32 * batch] = [-128] * (32 * batch)
    ds = [0, 1, 0x3C00, 0xFBFF, 0x7BFF, 0x7C00, 0x8001, 0xFFFF]
    ds = [ds[i % len(ds)] for i in range(blocks * 4 * batch)]
    w, expected = bytearray(), bytearray()
    for n in range(rows * blocks):
        scale = [1, 0x7F7FFFFF, 0xFF7FFFFF, 0x80000001, 0x7F800000, 0x3F800000][n % 6]
        w.extend(struct.pack("<I", scale))
        digits = [[rng.choice((-1, 0, 1)) if n else -1 for _ in range(128)] for _ in range(k)]
        for plane in digits:
            for i in range(0, 128, 4):
                w.append(sum({0: 0, 1: 1, -1: 2}[v] << (2 * j) for j, v in enumerate(plane[i : i + 4])))
        for q in range(4):
            z = [sum(d[q * 32 + i] * 3**p for p, d in enumerate(digits)) for i in range(32)]
            base = (n % blocks * 4 + q) * batch
            for lane in range(batch):
                a = [x[(base * 32 + 4 * batch * (i // 4) + 4 * lane + i % 4)] for i in range(32)]
                # Independent definition via character parity, no butterfly or byte split.
                raw = sum(
                    z[i] * sum((-v if (i & j).bit_count() % 2 else v) for j, v in enumerate(a))
                    for i in range(32)
                )
                h = ds[base + lane]
                ew, ex = (scale >> 23) & 255, (h >> 10) & 31
                coeff = raw * ((scale % 2**23) + int(ew != 0) * 2**23) * ((h % 1024) + int(ex != 0) * 1024)
                if (scale >> 31) != (h >> 15):
                    coeff = -coeff
                exp = max(1, ew) - 150 + max(1, ex) - 25
                if ew == 255 or ex == 31:
                    coeff, exp = 0, 1024
                expected.extend(struct.pack("<qii", coeff, exp, raw))
    return bytes(w), bytes(v % 256 for v in x), struct.pack(f"<{len(ds)}H", *ds), bytes(expected)


def replay(driver, cubin):
    ctx, mod = P(), P()
    checked(driver, "cuCtxCreate_v2", ref(ctx), U(0), Int(0))
    try:
        checked(driver, "cuModuleLoadData", ref(mod), c.cast(cubin, P))
        terms = 0
        for k in (2, 3):
            for batch in (1, 4, 8, 16, 31, 32):
                data = fixture(k, batch)
                pointers = []
                for blob in data:
                    addr = L()
                    checked(driver, "cuMemAlloc_v2", ref(addr), L(len(blob)))
                    pointers.append(addr)
                for addr, blob in zip(pointers[:3], data[:3], strict=True):
                    checked(driver, "cuMemcpyHtoD_v2", addr, B(blob), L(len(blob)))
                args = [*pointers, Int(3), Int(batch)]
                params = (P * 6)(*(c.addressof(arg) for arg in args))
                for depth in (1, 3):
                    fn = P()
                    checked(driver, "cuModuleGetFunction", ref(fn), mod, f"oz_k{k}_d{depth}".encode())
                    buf = c.create_string_buffer(len(data[-1]))
                    checked(driver, "cuMemsetD8_v2", pointers[-1], Int(0xA5), L(len(buf)))
                    checked(driver, "cuLaunchKernel", fn, 3, 1, 1, 32, 1, 1, 0, None, params, None)
                    checked(driver, "cuMemcpyDtoH_v2", buf, pointers[-1], L(len(buf)))
                    if buf.raw != data[-1]:
                        raise RuntimeError(f"Mismatch K{k} C{batch} D{depth}")
                    terms += len(buf) // 16
                for addr in pointers:
                    checked(driver, "cuMemFree_v2", addr)
        return terms
    finally:
        checked(driver, "cuCtxDestroy_v2", ctx)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cuda", type=Path)
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    folder = args.cuda / "bin"
    if os.name == "nt":
        os.add_dll_directory(str(folder))
        nv = c.CDLL(str(next(folder.glob("nvrtc64_*_0.dll"))))
    else:
        nv = c.CDLL(str(args.cuda / "lib64/libnvrtc.so"))
    source = (
        (ROOT / "stationary.cu")
        .read_text()
        .replace('#include "dot.cuh"', (ROOT / "dot.cuh").read_text().replace("#pragma once", ""))
        .encode()
    )
    result = {"source_sha256": hashlib.sha256(source).hexdigest(), "architectures": {}}
    arches = {"sm_89"}
    if not args.compile_only:
        driver = c.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        checked(driver, "cuInit", 0)
        major, minor = Int(), Int()
        checked(driver, "cuDeviceComputeCapability", ref(major), ref(minor), 0)
        native = f"sm_{major.value}{minor.value}"
        arches.add(native)
        name = c.create_string_buffer(128)
        checked(driver, "cuDeviceGetName", name, 128, 0)
        result["device"] = name.value.decode()
    for arch in sorted(arches):
        cubin = compile_kernel(nv, source, arch)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "check.cubin"
            path.write_bytes(cubin.raw)
            sass = subprocess.check_output([str(folder / "cuobjdump"), "--dump-sass", str(path)], text=True)
        ops = re.findall(r"(?m)^\s*/\*[0-9a-f]+\*/\s+(?:@!?\S+\s+)?([A-Z][A-Z0-9_.]*)", sass)
        fp = sorted(
            {
                op
                for op in ops
                if re.match(r"^(?:[FDH](?:ADD|MUL|F?MA|SET|MNMX|2|MMA)|MUFU|RRO|I2F|F2|FSEL|FSWZ)", op)
            }
        )
        if fp or len(ops) < 100 or sass.count("Function :") != 4:
            raise RuntimeError(f"SASS audit failed: {fp}, {len(ops)}")
        report = {
            "sha256": hashlib.sha256(cubin.raw).hexdigest(),
            "opcodes": sorted(set(ops)),
            "instructions": len(ops),
            "matching_fp": fp,
        }
        if not args.compile_only and native == arch:
            report["matched_terms"] = replay(driver, cubin)
        result["architectures"][arch] = report
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
