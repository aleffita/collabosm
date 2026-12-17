"""Manufacture exact edge cases for the 512-coordinate inverse on SM89.

Only integer symbols are populated. Run against the OZ_LIFT + OZ_PEEL
binary with PYTHONPATH=src python scripts/probe_oz_chain_walls.py BINARY.
"""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
from pathlib import Path

from probe_oz_chain_lift import check


def encode(a: tuple[int, ...]) -> bytes:
    if len(a) != 512 or not all(0 <= t <= 31 for t in a[256:]):
        raise ValueError("invalid test alphabet")
    out = bytearray()
    for i in range(0, 256, 32):
        out.extend(struct.pack("<H32b", 0, *a[i : i + 32]))
    for i in range(256, 512, 32):
        v = a[i : i + 32]
        bits = sum((b >> 4) << j for j, b in enumerate(v))
        out.extend(struct.pack("<HHI", 0, 0, bits))
        out.extend((v[j] & 15) + ((v[j + 16] & 15) << 4) for j in range(16))
    return bytes(out)


def adversarial() -> bytes:
    def single(i, x):
        return (0,) * i + (x,) + (0,) * (511 - i)

    zero = (0,) * 512
    lo = (-128,) * 256 + (0,) * 256
    hi = (127,) * 256 + (31,) * 256
    paths = [
        [zero],
        [lo],
        [hi],
        [zero] * 511 + [single(0, 1)],
        [zero] * 511 + [single(123, -1)],
        [single(255, 127)] * 511 + [single(255, 126)],
        [single(254, -128)] * 511 + [single(254, -127)],
        [single(510, 31)] * 511 + [single(510, 30)],
        [lo, hi] * 256,
        [hi, lo] * 255 + [hi],
        [hi, lo] * 57 + [single(193, -128)] * 397 + [single(193, -127)],
        [lo, hi] * 59 + [single(202, 127)] * 393 + [single(202, 126)],
        [hi, lo] * 45 + [zero] * 421 + [single(311, 1)],
    ]
    buf = bytearray(struct.pack("<I", len(paths)))
    for path in paths:
        buf.extend(struct.pack("<I", len(path)))
        buf.extend(bytes(2048))
        for idx, a in enumerate(path):
            buf.extend(struct.pack("<I", idx))
            buf.extend(encode(a))
    return bytes(buf)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("binary", type=Path)
    args = ap.parse_args()
    raw = adversarial()
    result = subprocess.run([str(args.binary.resolve())], input=raw, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace"))
    stats = check(raw, result.stdout)
    inverse = json.loads(result.stderr)["endpoint_inverse_gpu"]
    if not inverse["refined_walls"]:
        raise AssertionError("the exact fallback was not exercised")
    if inverse["compared_symbols"] != stats["checked_endpoint_only_host_symbols"]:
        raise AssertionError("inconsistent sample count")
    stats.update(endpoint_inverse_gpu=inverse, source="synthetic signed extremes and Voronoi walls")
    print(json.dumps(stats, sort_keys=True))


if __name__ == "__main__":
    main()
