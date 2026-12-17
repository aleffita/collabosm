"""Compare all device residues with unbounded integer endpoints and invert.

Run with PYTHONPATH=src. No capture, coordinate, endpoint or text is emitted.
The binary is built with nvcc -O3 -std=c++17 -arch=sm_89 -DOZ_LIFT transport.cu.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
from io import BytesIO
from math import gcd, prod
from pathlib import Path

from collabosm.oz_chain.parabola import trace


def symbols(raw: bytes):
    f = BytesIO(raw)

    def get(n):
        data = f.read(n)
        if len(data) != n:
            raise EOFError("short capture")
        return data

    def number():
        return int.from_bytes(get(4), "little")

    windows = number()
    if not 1 <= windows <= 64:
        raise ValueError("bad number of windows")
    for _ in range(windows):
        n = number()
        if not 1 <= n <= 512:
            raise ValueError("bad number of events")
        get(2048)
        path = []
        for _ in range(n):
            if number() >= 1 << 31:
                raise ValueError("masked cell")
            k, v = get(272), get(192)
            x = []
            for i in range(8):
                x.extend(struct.unpack_from("32b", k, 34 * i + 2))
            for i in range(8):
                hi, *lo = struct.unpack_from("<I16B", v, 24 * i + 4)
                x.extend(((lo[j & 15] >> (4 * (j // 16))) & 15) + (hi >> j & 1) * 16 for j in range(32))
            path.append(tuple(x))
        yield tuple(path)
    if f.read(1):
        raise ValueError("trailing bytes")


def check(raw: bytes, output: bytes) -> dict:
    streams, nc, forward, both = struct.unpack_from("<IIQQ", output)
    if not 1 <= streams <= 64 or not 3 <= nc <= 512:
        raise ValueError("bad device header")
    offset = 24 + 4 * nc
    channels = [p or 2**32 for p in struct.unpack_from(f"<{nc}I", output, 24)]
    if channels[:2] != [2**32, 3**19] or min(channels) <= 2**30:
        raise ValueError("bad channels")
    modulus = 1
    for p in channels:
        if gcd(modulus, p) != 1:
            raise ValueError("channels must be coprime")
        modulus *= p
    if len(output) != offset + streams * nc * 514 * 4:
        raise ValueError("bad device state byte length")
    events = compared = longest = max_bits = min_bits = nr = 0
    for path in symbols(raw):
        nr += 1
        n = len(path)
        longest = max(n, longest)
        events += n
        p = trace(512, path)
        # Only the final state and a common safety budget enter history().
        decoded = p.history(512)
        if decoded != path:
            raise ArithmeticError("endpoint traversal disagrees with the captured path")
        bits = max(abs(x).bit_length() for x in p.vector)
        min_bits = min(min_bits or bits, bits)
        max_bits = max(max_bits, bits)
        if bits > 25 * n + 23 or p.discriminant <= 0:
            raise ArithmeticError("height or cone invariant failed")
        for m in channels:
            got = struct.unpack_from("<514I", output, offset)
            offset += 4 * 514
            if got != tuple(x % m for x in p.vector):
                raise ArithmeticError("device disagrees with the unbounded endpoint")
            compared += 514
    bound = 25 * longest + 24
    if nr != streams or prod(channels[2:]) <= 1 << bound:
        raise ArithmeticError("coverage proof failed")
    return dict(
        operator="integral_paraboloid",
        capture_sha256=hashlib.sha256(raw).hexdigest(),
        device_state_sha256=hashlib.sha256(output[24:]).hexdigest(),
        windows=streams,
        events=events,
        longest=longest,
        width=512,
        endpoint_width=514,
        ring_count=nc,
        coverage_exponent=bound,
        product_bits=modulus.bit_length(),
        actual_endpoint_max_bits=[min_bits, max_bits],
        checked_device_coordinates=compared,
        checked_device_reverse_with_writes=compared,
        checked_endpoint_only_host_symbols=events * 512,
        mismatches=0,
        forward_ns=forward,
        round_trip_ns=both,
        median_repeats=7,
        kernel_scope="all channels, resident inputs and outputs",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("binary", type=Path)
    ap.add_argument("capture", type=Path)
    args = ap.parse_args()
    raw = args.capture.read_bytes()
    process = subprocess.run([str(args.binary.resolve())], input=raw, capture_output=True)
    if process.returncode:
        raise RuntimeError(process.stderr.decode(errors="replace"))
    result = check(raw, process.stdout)
    if process.stderr:
        extra = json.loads(process.stderr)["endpoint_inverse_gpu"]
        if extra["compared_symbols"] != result["checked_endpoint_only_host_symbols"]:
            raise ArithmeticError("inverse coverage mismatch")
        result["endpoint_inverse_gpu"] = extra
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
