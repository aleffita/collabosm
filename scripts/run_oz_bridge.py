"""Offline local Basalt CLI intervention. No endpoint, generated content or API credentials."""

import argparse
import hashlib
import json
import os
import re
import socket
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from collabosm.oz_h32.device import Device
from collabosm.oz_h32.exact import quantize
from collabosm.oz_h32.grid import Grid
from collabosm.oz_h32.rings import ExpertRings
from collabosm.oz_h32.wire import activation, output

SHA = "8f7999db6cc4e21f10c2a3f8dadfce90be759dff8082f2156ba99e6a8a9f1791"
LAYOUT = "f4028434df3895e4e2aec8c674ec146ea614316c612ee51c9461c9f9a99ceeb6"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(sock, n):
    data = bytearray()
    while len(data) < n:
        part = sock.recv(n - len(data))
        if not part:
            if data:
                raise EOFError("truncated packet")
            return b""
        data.extend(part)
    return bytes(data)


def fnv(payload):
    h = 14695981039346656037
    for v in payload:
        h = ((h ^ v) * 1099511628211) & ((1 << 64) - 1)
    return f"{h:016x}"


def decode(args, rings, mode):
    start = time.monotonic_ns()
    records = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        a, b = socket.socketpair()
        a.settimeout(180)
        env = dict(os.environ, OZ_H32_FD=str(b.fileno()))
        env.pop("OZ_H32_DIRECT", None)
        env.pop("OZ_H32_NATIVE", None)
        env.pop("OZ_H32_GRID", None)
        if mode in ("native", "stock"):
            env.pop("OZ_H32_FD", None)
        if mode == "native":
            env["OZ_H32_NATIVE"] = "1"
            env["CUDA_MODULE_LOADING"] = "EAGER"
            if args.grid:
                env["OZ_H32_GRID"] = "1"
        if mode == "direct":
            env["OZ_H32_DIRECT"] = "1"
        cmd = [
            str(args.binary),
            "--model",
            str(args.pack),
            "--tokens",
            args.tokens,
            "--max-new",
            str(args.steps),
            "--expert-profile",
            str(args.profile),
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
            "--dump-routing",
            str(root / "routing"),
            "--dump-mixed",
            str(root / "mixed"),
        ]
        with (
            (root / "log").open("wb") as log,
            a,
            b,
            subprocess.Popen(
                cmd,
                pass_fds=() if mode in ("native", "stock") else (b.fileno(),),
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            ) as proc,
        ):
            b.close()
            try:
                while hdr := read(a, 28):
                    magic, seq, layer, expert, slot, k, direct = struct.unpack("<7i", hdr)
                    if (
                        magic != 0x4F5A33
                        or seq != len(records) + 1
                        or layer != 39
                        or not 0 <= expert < 256
                        or slot < 0
                        or not 0 < k <= 64
                        or direct != int(mode == "direct")
                    ):
                        raise ValueError("wrong ABI")
                    x = read(a, 8192)
                    baseline = None if direct else read(a, 8192)
                    row = dict(sequence=seq, layer=layer, expert=expert, slot=slot, k=k, input_hash=sha(x))
                    before = time.monotonic_ns()
                    try:
                        q, shift = activation(x)
                        result, unit, denominator, h, lane = rings.run(rings.key(layer, expert), q, shift)
                        out = output(result, unit, denominator)
                    except OverflowError:
                        a.sendall(struct.pack("<2i", seq, 0))
                        records.append(dict(row, fallback="wide"))
                        continue
                    replace = mode != "shadow"
                    a.sendall(struct.pack("<2i", seq, int(replace)) + (out if replace else b""))
                    row.update(
                        shift=shift,
                        hit_lane=lane,
                        expert_hash=h,
                        out_hash=sha(out),
                        x_fnv=fnv(x),
                        y_fnv=fnv(out),
                        replaced=replace,
                        service_us=(time.monotonic_ns() - before) // 1000,
                    )
                    if baseline is not None:
                        # Post-reply side measurement only.
                        ref = np.frombuffer(baseline, dtype="<f4").astype(np.float64)
                        observed = np.frombuffer(out, dtype="<f4").astype(np.float64)
                        row.update(
                            original_hash=sha(baseline),
                            cos=float((ref @ observed) / (np.linalg.norm(ref) * np.linalg.norm(observed))),
                        )
                    records.append(row)
                status = proc.wait(timeout=180)
            except BaseException:
                proc.kill()
                raise
        text = (root / "log").read_text(errors="replace")
        if mode == "native":
            for id_, hit, ok, x, y in re.findall(
                r"OZ_ROW (\d+) ([01]) ([01]) ([0-9a-f]{16}) ([0-9a-f]{16})", text
            ):
                records.append(
                    dict(expert=int(id_), hit=bool(int(hit)), replaced=bool(int(ok)), x_fnv=x, y_fnv=y)
                )
        if status or (mode != "stock" and not records):
            raise RuntimeError(f"Basalt exit {status}, rows {len(records)}: {text[-1500:]}")
        matched = re.search(r"(?m)^output\s*:\s*([ 0-9]+)$", text)
        if not matched:
            raise RuntimeError(text[-800:])
        generated = [int(t) for t in matched.group(1).split()]
        if len(generated) != args.steps:
            raise ValueError("truncated decode")
        return dict(
            mode=mode,
            tokens=generated,
            route_sha256=digest(root / "routing"),
            mixed_sha256=digest(root / "mixed"),
            mixed_nonzero=any((root / "mixed").read_bytes()),
            records=records,
            wall_ms=(time.monotonic_ns() - start) // 1000000,
            native_hits=sum(r["hit"] for r in records) if mode == "native" else None,
            sidecar_cumulative=dict(hits=rings.hits, misses=rings.misses, evictions=rings.evicted),
        )


def confirmed(pack):
    # Same immutable file identity contract as the managed install.
    st = pack.stat()
    if st.st_size != 35169052635:
        return False
    receipt = pack.parent / ".collabosm-basalt-receipt.json"
    if receipt.is_file():
        data = json.loads(receipt.read_text())
        fields = ("dev", "ino", "size", "mtime_ns", "ctime_ns")
        if (
            data.get("revision") == "159226e3013b97f8d253ed12e81953cfa95db83a"
            and data.get("sha256") == SHA
            and data.get("stat") == {f: getattr(st, "st_" + f) for f in fields}
        ):
            return True
    return digest(pack) == SHA


def main(args):
    if not confirmed(args.pack):
        raise ValueError("wrong Mix33G")
    with args.pack.open("rb") as f:
        f.seek(19086180352)
        layout = f.read(1203)
        if sha(layout) != LAYOUT:
            raise ValueError("wrong layout")

        def load(layer, expert):
            index, gu, down, off, n = map(int, layout.splitlines()[layer + 1].split())
            if (index, gu, down, n) != (39, 12, 13, 1900544):
                raise ValueError("wrong format")
            f.seek(832569344 + off + n * expert)
            return f.read(n), gu, down

        d = Device(matrix=True)
        solver = Grid(args.grid) if args.grid else quantize
        rings = ExpertRings(d, SHA, LAYOUT + ("-grid" if args.grid else "-peak"), load, solver)
        print(
            json.dumps(
                dict(
                    binary=digest(args.binary),
                    profile=digest(args.profile),
                    pack=SHA,
                    device=d.info,
                    grid=digest(args.grid) if args.grid else None,
                    tokens=args.tokens,
                )
            ),
            flush=True,
        )
        try:
            previous = None
            if args.prefetch:
                start = time.monotonic_ns()
                rings.prefetch_observed(39, args.prefetch)
                print(
                    json.dumps(
                        dict(warm_start=args.prefetch, issue_us=(time.monotonic_ns() - start) // 1000)
                    ),
                    flush=True,
                )

            for mode in args.modes:
                result = decode(args, rings, mode)
                print(json.dumps(result, allow_nan=False), flush=True)
                if mode == "direct":
                    previous = result
                if mode == "native" and previous:

                    def trace(run):
                        return [(r["expert"], r.get("x_fnv"), r.get("y_fnv")) for r in run["records"]]

                    if trace(previous) != trace(result) or any(
                        previous[k] != result[k] for k in ("tokens", "route_sha256", "mixed_sha256")
                    ):
                        raise ValueError("native parity mismatch")

        finally:
            rings.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument(
        "--profile", type=Path, default=Path("/content/oz-source/data/profiles/qwen4exp-40x256.prof")
    )
    parser.add_argument("--grid", type=Path)
    parser.add_argument("--tokens", default="16,17,18,19")
    parser.add_argument("--prefetch", nargs="+", type=int, choices=range(256))
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("shadow", "replace", "direct", "native", "stock"),
        default=["shadow", "replace", "direct", "native"],
    )
    main(parser.parse_args())
