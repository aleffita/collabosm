"""Stream Mix33G v5 expert slices through H32 ternary packing. Never modify the input pack."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import ggufq
import numpy as np
from bench_oz_hot import Hot

LAYOUT = "f4028434df3895e4e2aec8c674ec146ea614316c612ee51c9461c9f9a99ceeb6"
HEADER = "0fbf8d8851921dffd68be167820a9d881007d40ee6defe7ae7c7c7161a777d37"
SAMPLES = {
    0: "47ae599c57e095d9f88dae06810b03c9e7abcc3450264311405125bb0a24a50e",
    20: "9ba9978e02d00e49baf90e62943401fb3c3345cc03c625c12177422781bad9b3",
    39: "f902a382e2415160f3a2f9beccc5b9b74180df6ad2c3486af55712d11a982d5a",
}
H = np.array(
    [[(-1) ** ((i & j).bit_count()) for j in range(32)] for i in range(32)], np.float32
) / np.float32(32**0.5)


def pack_h32(w, k):
    m = (3**k - 1) // 2
    tiles = (w.reshape(-1, 32) @ H).reshape(-1, 128)
    scales = np.maximum(abs(tiles).max(axis=1, keepdims=True), 1e-8) * 0.90 / m
    levels = np.rint(tiles / scales).clip(-m, m).astype(np.int16)
    rem = levels.copy()
    planes = [scales.view(np.uint8)]
    for _ in range(k):
        digit = (rem + 1) % 3 - 1
        rem = (rem - digit) // 3
        codes = np.where(digit < 0, 2, digit).astype(np.uint8).reshape(-1, 32, 4)
        planes.append(np.bitwise_or.reduce(codes << np.array([0, 2, 4, 6], np.uint8), axis=2))
    result = np.concatenate(planes, axis=1)
    # Re-read the actual wire bytes, including per-block scale, before dispatch.
    digits = (result[:, 4:].reshape(-1, k, 32, 1) >> np.array([0, 2, 4, 6], np.uint8)) & 3
    if (digits == 3).any() or rem.any():
        raise ValueError("noncanonical ternary code")
    restored = np.array([0, 1, -1], np.int16)[digits].reshape(-1, k, 128)
    signed = (restored * (3 ** np.arange(k, dtype=np.int16))[None, :, None]).sum(1, dtype=np.int16)
    if not np.array_equal(signed, levels):
        raise ValueError("roundtrip mismatch")
    rec = ((signed * result[:, :4].copy().view(np.float32)).reshape(-1, 32) @ H).reshape(w.shape)
    return result, signed.astype(np.int8), rec


def expert(payload, gu, down, k, hot, measure):
    cursor = 0
    data = {}
    for role, t in (("gate", gu), ("up", gu), ("down", down)):
        width = {12: 144, 13: 176, 23: 136}[t] * 4096
        quant = np.frombuffer(payload, dtype=np.uint8, count=width, offset=cursor)
        cursor += width
        w = ggufq.dequantize(quant, ggufq.GGMLQuantizationType(t)).reshape(
            -1, 512 if role == "down" else 2048
        )
        if not np.isfinite(w).all():
            raise ValueError("invalid weight")
        start = time.perf_counter()
        packed, signed, rec = pack_h32(w, k)
        elapsed = time.perf_counter() - start
        signal = np.linalg.norm(w)
        err = np.linalg.norm(w - rec)
        data[role] = {
            "input_type": t,
            "output_bytes": packed.nbytes,
            "sha256": hashlib.sha256(packed).hexdigest(),
            "pack_and_check_s": elapsed,
            "cos": float((w * rec).sum() / (signal * np.linalg.norm(rec))),
            "snr_db": float(20 * np.log10(signal / err)),
            "hot": hot.check(signed, measure and role == "gate"),
        }
    if cursor != len(payload):
        raise ValueError("wrong blob stride")
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--layers", default="0,20,39")
    parser.add_argument("--experts", default="71")
    parser.add_argument("--planes", default="2,3")
    args = parser.parse_args()
    if bool(args.pack) == bool(args.samples):
        raise ValueError("select one source")
    if args.pack:
        f = args.pack.open("rb")
        if hashlib.sha256(f.read(65536)).hexdigest() != HEADER or args.pack.stat().st_size != 35169052635:
            raise ValueError("wrong pack")
        f.seek(19086180352)
        layout = f.read(1203)
    else:
        layout = (args.samples / "layout").read_bytes()
    if hashlib.sha256(layout).hexdigest() != LAYOUT:
        raise ValueError("wrong expert layout")
    hot = Hot()
    print(
        json.dumps(
            {"kernel": hot.info, "ggufq": hashlib.sha256(Path(ggufq.__file__).read_bytes()).hexdigest()}
        ),
        flush=True,
    )
    for layer in map(int, args.layers.split(",")):
        if not 0 <= layer < 40:
            raise ValueError("bad layer")
        index, gu, down, off, n = map(int, layout.splitlines()[1 + layer].split())
        if index != layer:
            raise ValueError("unordered layer")
        for e in map(int, args.experts.split(",")):
            if not 0 <= e < 256:
                raise ValueError("bad expert")
            start = 832569344 + off + n * e
            if args.pack:
                f.seek(start)
                payload = f.read(n)
            else:
                if e != 71 or layer not in SAMPLES:
                    raise ValueError("sample unavailable")
                payload = (args.samples / f"e{layer}").read_bytes()
            digest = hashlib.sha256(payload).hexdigest()
            if e == 71 and layer in SAMPLES and digest != SAMPLES[layer]:
                raise ValueError("wrong sample")
            for k in map(int, args.planes.split(",")):
                if k not in (2, 3):
                    raise ValueError("bad plane count")
                print(
                    json.dumps(
                        {
                            "layer": layer,
                            "expert": e,
                            "offset": start,
                            "bytes": n,
                            "sha256": digest,
                            "k": k,
                            "projections": expert(payload, gu, down, k, hot, e == 71),
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
