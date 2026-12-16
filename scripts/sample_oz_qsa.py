"""Run only the CLI-only 06fd7ec sample patch in an isolated L4 VM.

Keep the owner-only binary in /tmp until all offline oracle probes are done.
Only emit hashes, dimensions and counts. Never run with private prompts.
"""

import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
from pathlib import Path

from run_oz_bridge import confirmed, digest

TRACE = Path("/tmp/oz-rotated.bin")
BIN = Path("/content/oz-diagnostic")
PROFILE = Path("/content/oz-source/data/profiles/qwen4exp-40x256.prof")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", action="store_true")
    geometry = parser.parse_args().geometry
    trace = Path("/tmp/oz-geometry-checked.bin") if geometry else TRACE
    binary = Path("/content/oz-geometry") if geometry else BIN
    (pack,) = Path("/content/models").glob("**/*.basalt")
    if trace.exists() or trace.is_symlink() or not confirmed(pack):
        raise ValueError("expected a fresh diagnostic slot and pinned Mix33G")
    tokens = ",".join(str(16 + i % 87) for i in range(384))
    argv = [
        str(binary),
        "--model",
        str(pack),
        "--tokens",
        tokens,
        "--max-new",
        "8",
        "--expert-profile",
        str(PROFILE),
        "--expert-cache",
        "1024",
        "--kv",
        "k8v5",
        "--max-context",
        "4096",
        "--spec",
        "4",
        "--prefill",
        "512",
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith("OZ_")}
    env["OZ_CLI_SAMPLE"] = "1"
    if geometry:
        env["OZ_CLI_GEOMETRY"] = "1"
    proc = subprocess.run(argv, capture_output=True, env=env, umask=0o077, timeout=120)
    if proc.returncode or not trace.exists():
        print(
            dict(
                exit=proc.returncode,
                diagnostics=[
                    line
                    for line in proc.stderr.decode(errors="ignore").splitlines()
                    if line.startswith("OZ_SAMPLE")
                ],
            )
        )
        raise ValueError("missing CLI probe")
    b = trace.read_bytes()
    (n,) = struct.unpack_from("<I", b)
    if not 1 <= n <= 32:
        raise ValueError("missing rows")
    off = 4
    counts = []
    for _ in range(n):
        (m,) = struct.unpack_from("<i", b, off)
        if not 1 <= m <= 512 or not any(b[off + 4 : off + 1028]) or not any(b[off + 1028 : off + 2052]):
            raise ValueError("invalid query")
        off += 2052
        ids = [struct.unpack_from("<i", b, off + 468 * i)[0] for i in range(m)]
        if min(ids) < 0 or len(set(ids)) != m:
            raise ValueError("masked or duplicate row")
        counts.append(m)
        off += 468 * m
    if off != len(b):
        raise ValueError("trailing bytes")
    extra = {}
    if geometry:
        rows = re.findall(
            r"OZ_ENDPOINT_VERIFIED ([01]) (\d+) ([a-f0-9]{16})", proc.stderr.decode(errors="ignore")
        )
        # Independent right replay in transport.cu over the original immutable trace.
        expected = [("0", "32", "ead01012c8aea251"), ("1", "32", "49ce8e70809a1aff")]
        same = (
            hashlib.sha256(b).hexdigest()
            == "f044132bada131b422ad8645ff400f592dfea5e7aa12ee8713a5633547215ff1"
        )
        if not same or rows != expected:
            raise ValueError(f"live/oracle discrepancy, same_trace={same}, digests={rows}")
        extra = dict(
            endpoint_digests=rows,
            events=sum(counts),
            entries_per_ring=n * 257 * 257,
            exact_entrywise_right_replay=True,
            replaced_attention_outputs=0,
            matching_trace=same,
        )
    print(
        json.dumps(
            dict(
                pin="06fd7ec4c433a9f60340a9c4ed7046c27b28e1ca",
                binary=digest(binary),
                profile=digest(PROFILE),
                prompt="16+i%87 for i=0..383",
                head=0,
                reference_qsa_score_scale="1/16",
                **extra,
                selected=counts,
                bytes=len(b),
                trace_sha256=hashlib.sha256(b).hexdigest(),
            )
        )
    )


if __name__ == "__main__":
    main()
