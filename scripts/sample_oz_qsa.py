"""Run only the CLI-only 06fd7ec sample patch in an isolated L4 VM.

Keep the owner-only binary in /tmp until all offline oracle probes are done.
Only emit hashes, dimensions and counts. Never run with private prompts.
"""

import hashlib
import json
import os
import struct
import subprocess
from pathlib import Path

from run_oz_bridge import confirmed, digest

TRACE = Path("/tmp/oz-rotated.bin")
BIN = Path("/content/oz-diagnostic")
PROFILE = Path("/content/oz-source/data/profiles/qwen4exp-40x256.prof")


def main():
    (pack,) = Path("/content/models").glob("**/*.basalt")
    if TRACE.exists() or TRACE.is_symlink() or not confirmed(pack):
        raise ValueError("expected a fresh diagnostic slot and pinned Mix33G")
    tokens = ",".join(str(16 + i % 87) for i in range(384))
    argv = [
        str(BIN),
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
    proc = subprocess.run(argv, capture_output=True, env=env, umask=0o077, timeout=120)
    if proc.returncode or not TRACE.exists():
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
    b = TRACE.read_bytes()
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
    print(
        json.dumps(
            dict(
                pin="06fd7ec4c433a9f60340a9c4ed7046c27b28e1ca",
                binary=digest(BIN),
                profile=digest(PROFILE),
                prompt="16+i%87 for i=0..383",
                head=0,
                scale="1/16",
                selected=counts,
                bytes=len(b),
                trace_sha256=hashlib.sha256(b).hexdigest(),
            )
        )
    )


if __name__ == "__main__":
    main()
