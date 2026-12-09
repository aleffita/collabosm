"""Measure or warm file-backed Engram pages without pinning or modifying weights."""

from __future__ import annotations

import argparse
import ctypes
import json
import mmap
import os
import struct
from pathlib import Path

GIB = 1 << 30
PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")


def available_bytes() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable not reported by the VM")


def ranges(model: Path) -> list[tuple[Path, int, int]]:
    regions = []
    for path in sorted(model.glob("*.safetensors")):
        with path.open("rb") as weights:
            header_size = struct.unpack("<Q", weights.read(8))[0]
            if header_size > 128 << 20:
                raise ValueError("Invalid safetensors header size")
            header = json.loads(weights.read(header_size))
        for name, tensor in header.items():
            if "ngram_embedding." not in name or not name.endswith(".weight"):
                continue
            start, end = (8 + header_size + value for value in tensor["data_offsets"])
            if not 8 + header_size <= start < end <= path.stat().st_size:
                raise ValueError(f"Invalid Engram data offsets in {path.name}")
            regions.append((path, start, end))
    if not regions:
        raise ValueError("No Engram weight ranges found in the selected checkpoint")
    return regions


def resident_bytes(regions: list[tuple[Path, int, int]]) -> int:
    mincore = ctypes.CDLL(None, use_errno=True).mincore
    mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
    resident = 0
    for path, start, end in regions:
        aligned = start - start % PAGE_SIZE
        length = end - aligned
        pages = (length + PAGE_SIZE - 1) // PAGE_SIZE
        with path.open("rb") as weights, mmap.mmap(
            weights.fileno(), length, access=mmap.ACCESS_COPY, offset=aligned
        ) as view:
            address = ctypes.addressof(ctypes.c_char.from_buffer(view))
            vector = (ctypes.c_ubyte * pages)()
            if mincore(address, length, vector):
                raise OSError(ctypes.get_errno(), "mincore")
            resident += min(end - start, sum(value & 1 for value in vector) * PAGE_SIZE)
    return resident


def warm(regions: list[tuple[Path, int, int]], limit: int, reserve: int) -> int:
    bytes_read = 0
    total = sum(end - start for _, start, end in regions)
    budget = min(limit, max(0, available_bytes() - reserve), total)
    with mmap.mmap(-1, 4 << 20) as scratch:
        for path, start, end in regions:
            # Spread the optional read budget proportionally across the table's shards.
            target = start + (end - start) * budget // total
            with path.open("rb") as weights:
                while start < target and available_bytes() >= reserve:
                    count = min(len(scratch), target - start)
                    with memoryview(scratch)[:count] as buffer:
                        got = os.preadv(weights.fileno(), [buffer], start)
                    if not got:
                        raise EOFError(f"Unexpected end of {path.name}")
                    start += got
                    bytes_read += got
    return bytes_read


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--warm-gib", type=float, default=0)
    parser.add_argument("--reserve-gib", type=float, default=8)
    args = parser.parse_args()
    if not 0 <= args.warm_gib <= 32 or not 4 <= args.reserve_gib <= 64:
        parser.error("Warm budget must be 0–32 GiB and reserve 4–64 GiB")
    regions = ranges(args.model)
    before = resident_bytes(regions)
    read = warm(regions, int(args.warm_gib * GIB), int(args.reserve_gib * GIB)) if args.warm_gib else 0
    print(json.dumps({
        "table_bytes": sum(end - start for _, start, end in regions),
        "resident_before_bytes": before,
        "resident_after_bytes": resident_bytes(regions),
        "read_bytes": read,
        "available_after_bytes": available_bytes(),
    }))


if __name__ == "__main__":
    main()
