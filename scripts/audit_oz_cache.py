"""Aggregate-only read of the Basalt 06fd7ec conversation store. Offline snapshot."""

import argparse
import hashlib
import json
import struct
from collections import Counter
from itertools import combinations
from pathlib import Path


def inspect(p):
    with p.open("rb") as f:
        h = struct.unpack_from("<8s4I4Q18q9q2I7Q", f.read(4096))
        if (
            h[0] != b"BASALTCV"
            or h[8] != p.stat().st_size
            or h[39] != 96 * h[36]
            or h[36] > 5000
            or h[38] + h[39] > h[8]
        ):
            raise ValueError("bad header")
        f.seek(h[38])
        records = list(struct.iter_unpack("<2I3Q8q", f.read(h[39])))
        if any(s[2] + s[3] > h[8] for s in records):
            raise ValueError("section past EOF")
        return h, records, p


def read_bytes(entry, kind, idx=0, off=0, n=None):
    _, sections, p = entry
    (s,) = [s for s in sections if (s[0], s[1]) == (kind, idx)]
    if n is None:
        n = s[3]
    if off < 0 or n < 0 or off + n > s[3] or n > 1 << 20:
        raise ValueError("bad size")
    with p.open("rb") as f:
        f.seek(s[2] + off)
        data = f.read(n)
    if len(data) != n:
        raise EOFError("truncated")
    return data


def audit(root, probe):
    cache = [inspect(p) for p in root.rglob("*.bcs") if p.is_file() and not p.is_symlink()]
    files = Counter()
    volume = Counter()
    counts = Counter()
    totals = Counter()
    for h, sections, _ in cache:
        files[h[3]] += 1
        volume[h[3]] += h[8]
        for s in sections:
            counts[s[0]] += 1
            totals[s[0]] += s[3]
    blocks = {(h[5], h[6]): (h, s, p) for h, s, p in cache if h[3] == 1}
    if len(blocks) != files[1]:
        raise ValueError("duplicate block")
    manifests = sorted((e for e in cache if e[0][3] == 0), key=lambda e: -e[0][29])
    paths = []
    geometry = []
    for e in manifests:
        h, sections, _ = e
        keys = struct.unpack(f"<{h[34]}Q", read_bytes(e, 4)) if h[34] else ()
        path = [(h[5], k) for k in keys]
        for j, key in enumerate(path):
            b = blocks[key][0]
            if (b[35], b[32], b[33]) != (j, h[32], 4096):
                raise ValueError("wrong block")
        paths.append(path)

        def variants(kind, sections=sections):
            return [
                dict(meta=k, count=c) for k, c in Counter(s[5:] for s in sections if s[0] == kind).items()
            ]

        geometry.append(
            dict(
                positions=h[29],
                layers=h[32],
                checks=h[31],
                blocks=h[34],
                tail_positions=h[29] - 4096 * h[34],
                pages_4_ceil=(h[29] + 3) // 4,
                heads=variants(20),
                rates=variants(26),
            )
        )
    refs = Counter(k for path in paths for k in path)
    common = Counter(
        next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))
        for a, b in combinations(paths, 2)
    )
    result = dict(
        file_counts=files,
        file_bytes=volume,
        total_bytes=sum(volume.values()),
        versions=sorted({e[0][1] for e in cache}),
        section_counts=counts,
        section_bytes=totals,
        manifests=geometry,
        block_occurrences=sum(refs.values()),
        unique_referenced=len(refs),
        orphan_blocks=len(blocks) - len(refs),
        references_per_block_hist=Counter(refs.values()),
        pairwise_common_block_hist=common,
        state_positions=sorted(h[35] for h, s, p in cache if h[3] == 2),
    )
    if probe:
        from collabosm.oz_chain import k8v5

        result["probe_sha256"] = hashlib.sha256(Path(k8v5.__file__).read_bytes()).hexdigest()
        result["head"] = 0
        result["positions_half_open"] = [3840, 4224]
        result["kv_layers"] = []
        if geometry[0]["positions"] < 4224:
            raise ValueError("short context")
        for i in range(min(8, geometry[0]["layers"])):
            (head,) = [s for s in manifests[0][1] if s[:2] == (20, i)]
            if head[5] != 5 or head[6] < 4224 or head[7:10] != (2, 256, 4):
                raise ValueError("not 2-head paged K8V5")
            rows = []
            for t in range(3840, 4224):
                b, pos = divmod(t, 4096)
                e = blocks[paths[0][b]]
                row = pos // 4 * 2 * 4 + pos % 4
                rows.append((read_bytes(e, 21, i, row * 272, 272), read_bytes(e, 22, i, row * 192, 192)))
            result["kv_layers"].append(k8v5.probe_heads(rows))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.probe)))
