"""Aggregate replay of explicitly captured public QSA windows, no text emitted."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import subprocess
from pathlib import Path

from collabosm.oz_chain import attention as att
from collabosm.oz_chain import k8v5, t8


def records(path):
    u32 = struct.Struct("<I")
    with path.open("rb") as f:
        def get(n):
            x = f.read(n)
            if len(x) != n:
                raise EOFError("truncated capture")
            return x

        count, = u32.unpack(get(4))
        if not 0 < count <= 256:
            raise ValueError("wrong record count")
        for _ in range(count):
            n, = u32.unpack(get(4))
            if not 0 < n <= 512:
                raise ValueError("wrong sample length")
            q = att.vector(get(1024))
            ref = att.vector(get(1024))
            samples = [(u32.unpack(get(4))[0], get(272), get(192)) for _ in range(n)]
            if any(i >= 1 << 31 for i, *_ in samples):
                raise ValueError("negative cell")
            yield q, ref, samples
        if f.read(1):
            raise ValueError("trailing data")


def ppm(a, b):
    aa = sum(x * x for x in a)
    bb = sum(x * x for x in b)
    ab = sum(x * y for x, y in zip(a, b, strict=True))
    if not aa or not bb:
        return None
    return k8v5.nearest(ab * 10**12, math.isqrt(aa * bb * 10**12))


def sketch(x):
    # Fixed query-independent signed projection into HGC T8, then the
    # least-squares sign support for a common nonnegative amplitude.
    signs = [(-1 if (j * 43 + j * j * 7) % 103 < 50 else 1) for j in range(32)]
    a = [sum(x[j * 8 + i] * signs[j] for j in range(32)) for i in range(8)]
    ids = sorted(range(8), key=lambda i: -abs(a[i]))
    best_n, best, s = 1, 0, 0
    for n, k in enumerate(ids, 1):
        s += abs(a[k])
        if s * s * best_n > best * n:
            best_n, best = n, s * s
    out = [0] * 8
    for j in ids[:best_n]:
        out[j] = (a[j] > 0) - (a[j] < 0)
    return t8.encode(out)


def fingerprint(rows):
    x = 0
    for pair in rows:
        for n in pair:
            x = (x ^ n) * 1099511628211 & ((1 << 64) - 1)
    return f"{x:016x}"


def probe(i, q, reference, samples, exe):
    n = len(samples)
    rows = [(k, v) for _, k, v in samples]
    meta, scale = att.directory(q, rows)
    unpacked = [k8v5.decode_head(k, v) for k, v in rows]
    qr, _ = att.reduce_query(q)
    for row, (k, v) in zip(meta, unpacked, strict=True):
        if row.score != sum(a * b for a, b in zip(qr, k, strict=True)):
            raise ArithmeticError("score mismatch")
        if v != att.values(rows[row.index][1]):
            raise ArithmeticError("inconsistent V layout")
    exact_rows = [(x.score, unpacked[x.index][1]) for x in meta]
    full, bits = k8v5.certified_read(exact_rows, scale, (48, 72, 112, 168))
    rounded = [k8v5.nearest(x, 1 << 125) for x in reference]
    error = [abs(x - y) for x, y in zip(full, rounded, strict=True)]
    reads = {}
    for frac in (24, 16, 8):
        answer = att.delayed(meta, lambda j: att.values(rows[j][1]), scale, frac)
        if frac == 24:
            target = full
        else:
            # Apply the final scale before any rounding. This is a fresh
            # full read at the reported precision, not a double rounding.
            target = att.delayed(meta, lambda j: unpacked[j][1], scale, frac, block=n).components
        if answer.components != target:
            raise ArithmeticError("interval stop disagrees with full read")
        reads[str(frac)] = dict(read=len(answer.reads), avoided=answer.skipped, bits=answer.exponent_bits)
    qcode = sketch(q)
    keys = [sketch(k) for k, _ in unpacked]
    vals = [v for _, v in unpacked]
    projection = {}
    for j, mode in enumerate(("dot", "phase")):
        weights = [t8.weight(qcode, k, mode) for k in keys]
        pred = [sum(w * v[d] for w, v in zip(weights, vals, strict=True)) for d in range(256)]
        obs = {"cosine_ppm_vs_exact": ppm(pred, full)}
        # Only this scalar control goes to the stationary device kernel.
        dim = i % 256
        mx = max(1, *(abs(v[dim]) for v in vals))
        events = [
            t8.Event(qcode, k, k8v5.nearest(127 * v[dim], mx), 0, (r * 7 % 255) - 127)
            for r, (k, v) in enumerate(zip(keys, vals, strict=True))
        ]
        out = t8.evaluate(events, mode)
        if out[-1] != (sum(weights), sum(e.value * w for e, w in zip(events, weights, strict=True))):
            raise ArithmeticError("stationary and product read differ")
        if exe:
            proc = subprocess.run(
                [str(exe), "1", str(n), str(j), "1", "1", "stdin"],
                input=t8.wire(events), capture_output=True, check=True, timeout=60,
            )
            gpu = json.loads(proc.stdout)
            rev = t8.evaluate(events, mode, transpose=True)
            if gpu["digest"] != [fingerprint(out), fingerprint(rev)]:
                raise ArithmeticError("CUDA does not agree with Python")
            obs["cuda_both_directions"] = gpu["checked_forward_and_reverse_rows"]
        projection[mode] = obs
    return dict(
        index=i, rows=n, unique_ids=len({j for j, _, _ in samples}),
        unique_projected_keys=len(set(keys)), unique_integer_scores=len({x.score for x in meta}),
        exact_rotated_cosine_ppm_vs_engine=ppm(full, reference),
        max_abs_error_q24=max(error), sum_abs_error_q24=sum(error), components=len(full),
        scale_bits=scale.bit_length(), full_exp_bits=bits, value_reads=reads, projected=projection,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--t8", type=Path)
    args = parser.parse_args()
    if args.trace.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("oversized trace")
    paths = [Path(__file__), *(Path(m.__file__) for m in (att, k8v5, t8)), args.trace]
    if args.t8:
        paths.append(args.t8)
    print(json.dumps(dict(sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})))
    for i, (q, ref, samples) in enumerate(records(args.trace)):
        print(json.dumps(probe(i, q, ref, samples, args.t8.resolve() if args.t8 else None)), flush=True)


if __name__ == "__main__":
    main()
