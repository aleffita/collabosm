"""Check every emitted integer decision against unbounded causal states."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
from pathlib import Path

from probe_oz_chain_lift import symbols
from probe_oz_chain_walls import adversarial

from collabosm.oz_chain.parabola import State


def fwht(vector):
    x = list(vector)
    step = 1
    while step < len(x):
        for i in range(0, len(x), 2 * step):
            for j in range(i, i + step):
                a, b = x[j], x[j + step]
                x[j], x[j + step] = a + b, a - b
        step *= 2
    return x


def compare(raw: bytes, out: bytes):
    linear, tiled = struct.unpack_from("<QQ", out)
    pos = 16
    equal = zero = switched = previous = high = rows = windows = open_runs = max_run = 0
    for s, path in enumerate(symbols(raw)):
        p = State.genesis(512)
        windows += 1
        prior = [0] * 512
        lengths = [0] * 512
        for t, a in enumerate(path):
            p = p.advance(a)
            rows += 1
            got = struct.unpack_from("<512I", out, pos)
            pos += 2048
            # Transform the full unbounded state independently at every cut.
            y = fwht(p.x)
            v = fwht(a)
            high = max(high, p.m.bit_length())
            for j in range(512):
                c = (j * 97 + t * 73 + s * 137) % 257 - 128
                z = y[j]
                d = z - v[j] * p.m
                q = z - c * p.m
                if not -p.m < d < p.m:
                    raise ArithmeticError("outside the unit band")
                sign = (d > 0) - (d < 0)
                az = (z > 0) - (z < 0)
                ac = (q > 0) - (q < 0)
                ref = ((v[j] + 65536) << 6) | ((az + 1) << 4) | ((ac + 1) << 2) | (sign + 1)
                if got[j] != ref:
                    raise ArithmeticError(f"order discrepancy at window {s}, row {t}, character {j}")
                equal += int(v[j] == c)
                zero += int(not v[j])
                switched += int(not v[j] and az != 0)
                previous += int(sign != 0)
                if v[j] == prior[j]:
                    lengths[j] += 1
                    if not t % 32 and t:
                        open_runs += 1
                else:
                    lengths[j] = 1
                max_run = max(max_run, lengths[j])
            prior = v
    if pos != len(out):
        raise ArithmeticError("unparsed output")
    return dict(
        operator="integer_character_walls",
        capture_sha256=hashlib.sha256(raw).hexdigest(),
        result_sha256=hashlib.sha256(out[16:]).hexdigest(),
        events=rows,
        windows=windows,
        characters=512,
        compared_bands=rows * 512,
        compared_signs=rows * 512 * 3,
        ties_at_v_decided_by_history=previous,
        zero_last_character=zero,
        zero_with_nonzero_history=switched,
        ties_at_dynamic_threshold=equal,
        runs_crossing_tile_edges=open_runs,
        max_run=max_run,
        max_mass_bits=high,
        direct_ns=linear,
        tiled_ns=tiled,
        tile=32,
        median_repeats=7,
        mismatches=0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("binary", type=Path)
    ap.add_argument("capture", type=Path)
    args = ap.parse_args()
    for source, raw in [("selected", args.capture.read_bytes()), ("synthetic", adversarial())]:
        job = subprocess.run([str(args.binary.resolve())], input=raw, capture_output=True)
        if job.returncode:
            raise RuntimeError(job.stderr.decode(errors="replace"))
        stats = compare(raw, job.stdout)
        print(json.dumps(dict(source=source, **stats), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
