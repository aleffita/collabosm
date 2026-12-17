"""Exact integer matrix replay using mixed per-block gains, plus a separate FP quality audit."""

import hashlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import ggufq
import numpy as np
import torch
from bench_oz_hot import Hot
from replay_oz_experts import LAYOUT, SAMPLES, pack_h32

from collabosm.oz_h32.device import Expert, Projection
from collabosm.oz_h32.exact import align_q8, decode, matrix_bound, optimal, quantize, refit, walsh


def project(hot, signed, peak, width, x, aligned):
    height = signed.size // width
    cycles = width // 32
    rows = height * cycles
    bound = matrix_bound(peak, aligned, width)
    scales = torch.as_tensor(aligned, device="cuda")
    levels = signed.reshape(height, cycles, 32).transpose(1, 0, 2).copy()
    w = torch.as_tensor(levels, device="cuda")
    offsets = torch.empty((rows + 1) // 2, device="cuda", dtype=torch.uint8)
    centered = torch.empty((8, rows), device="cuda", dtype=torch.int32)
    hot.launcher("prepare_offset", [w, centered, offsets], rows, (rows + 3) // 4, 1)()
    gains = torch.as_tensor(peak.reshape(height, -1).T.copy(), device="cuda")
    acts = torch.as_tensor(x, device="cuda")
    out = torch.empty((len(x), height), device="cuda", dtype=torch.int64)
    hot.launcher(
        "project",
        [centered, offsets, gains, acts, scales, out],
        height,
        (height + 127) // 128,
        len(x),
        cycles,
    )()
    # Independent dense reconstruction, then one exact int64 matrix multiply.
    h = np.array([[(-1) ** ((i & j).bit_count()) for j in range(32)] for i in range(32)], dtype=np.int64)
    projected = signed.reshape(-1, 32).astype(np.int64) @ h
    recovered = 9 * peak[:, None] * projected.reshape(-1, 128)
    reference = (x.astype(np.int64) * np.repeat(aligned, 32, axis=1)) @ recovered.reshape(height, width).T
    if not np.array_equal(reference, out.cpu().numpy()):
        raise ValueError("matrix mismatch")
    hot.launcher("embed", [centered, offsets], rows, (rows + 127) // 128, 1)()
    out.fill_(-1)
    hot.launcher(
        "project_embedded",
        [centered, gains, acts, scales, out],
        height,
        (height + 127) // 128,
        len(x),
        cycles,
    )()
    if not np.array_equal(reference, out.cpu().numpy()):
        raise ValueError("embedded matrix mismatch")
    return reference, recovered, bound


def audit(payload, kind, width, hot):
    w = decode(payload, kind)
    x = np.random.default_rng(20261216).integers(-128, 128, (8, width), dtype=np.int8)
    x[0] = -128
    x[1] = 127
    levels, peak = quantize(w, 3)
    # Include varying non-power-of-two scale mantissas and exact zero per quarter.
    words = np.resize(
        np.array([0x3400, 0x3A00, 0x4000, 0x3C00, 0x0000, 0x3800], dtype=np.uint16), (8, width // 32)
    )
    words[0] = 0x3C00
    words[1] = 0x3800
    aligned, unit = align_q8(words)
    numerator, recovered, bound = project(hot, levels, peak, width, x, aligned)
    for embedded in (False, True):
        resident = Projection(hot, payload, kind, width, embedded=embedded)
        for n in (1, len(x)):
            out, mul, den = resident(x[:n], words[:n])
            if (
                den != 320 * 13 * 2**48
                or not np.array_equal(unit[:n], mul)
                or not np.array_equal(numerator[:n], out.cpu().numpy())
            ):
                raise RuntimeError("resident projection discrepancy")
    record = {
        "rows": len(numerator[0]),
        "matches": numerator.size,
        "numerator_sha256": hashlib.sha256(numerator).hexdigest(),
        "denominator": 320 * 13 * 2**24,
        "peak_max": int(peak.max()),
        "bound": bound,
        "activation_units_2m24": unit.tolist(),
        "ls": [],
    }
    for idx in (0, len(w) // 2, len(w) - 1):
        u = walsh(w[idx]).tolist()
        best, scale = optimal(u, 13)
        loss = sum((v - scale * b) ** 2 for v, b in zip(u, best, strict=True))
        prior = Fraction(9 * int(peak[idx]), 130)
        baseline = sum((v - prior * b) ** 2 for v, b in zip(u, levels[idx].tolist(), strict=True))
        gain = refit(u, levels[idx])
        fixed_loss = sum((v - gain * b) ** 2 for v, b in zip(u, levels[idx].tolist(), strict=True))
        if not loss <= fixed_loss <= baseline:
            raise ValueError("oracle failed")
        record["ls"].append(
            {
                "block": idx,
                "refit_sse_ratio": str(fixed_loss / baseline) if baseline else "0",
                "sse_ratio": str(loss / baseline) if baseline else "0",
            }
        )
    # Everything below is a comparator; it cannot influence integer execution.
    gg = ggufq.dequantize(np.frombuffer(payload, np.uint8), ggufq.GGMLQuantizationType(kind)).reshape(-1, 128)
    _, old, _ = pack_h32(gg, 3)
    exact = w.astype(np.float64) / 2**24
    ideal = (x.astype(np.float64) * np.repeat(aligned, 32, axis=1)) @ exact.reshape(-1, width).T
    observed = numerator.astype(np.float64) / record["denominator"]
    record.update(
        gguf_float_word_differences=int(np.count_nonzero(exact != gg)),
        rounded_level_differences=int(np.count_nonzero(old != levels)),
        matrix_snr_db=20 * math.log10(np.linalg.norm(ideal) / np.linalg.norm(observed - ideal)),
        weight_snr_db=20
        * math.log10(np.linalg.norm(exact) / np.linalg.norm(exact - recovered / record["denominator"])),
    )
    return record


def audit_expert(payload, gu, down, hot, pack=quantize):
    expert = Expert(hot, payload, gu, down, pack=pack)
    x = np.random.default_rng(403).integers(-128, 128, (8, 2048), dtype=np.int8)
    actual, units, den = expert(x)
    first, unit_one, _ = expert(x[:1])
    if not torch.equal(first, actual[:1]) or not torch.equal(unit_one, units[:1]):
        raise ValueError("C1 differs from C8")

    def weights(raw, kind, width):
        w = decode(raw, kind)
        q, peak = pack(w, 3)
        return (9 * peak[:, None] * walsh(q)).reshape(-1, width), w.reshape(-1, width)

    n = {23: 136, 12: 144}[gu] * 4096
    g, g0 = weights(payload[:n], gu, 2048)
    u, u0 = weights(payload[n : 2 * n], gu, 2048)
    d, d0 = weights(payload[2 * n :], down, 512)

    def fixed(y):
        a = abs(y)
        return np.sign(y) * ((a + 68157440) // 136314880)

    gate = fixed(x.astype(np.int64) @ g.T)
    up = fixed(x.astype(np.int64) @ u.T)
    one = 1 << 30
    e = np.where(abs(gate) >= 16 * 65536, 0, one - abs(gate))
    for _ in range(14):
        e = (e * e + one // 2) // one
    sig = (one * one) // (one + e)
    sig = np.where(gate < 0, one - sig, sig)
    h = ((gate * sig + one // 2) // one) * up
    step = np.array([1 << max(8, ((int(v) - 1) // 127).bit_length()) for v in abs(h).max(axis=1)], np.int64)
    q = np.sign(h) * ((abs(h) + step[:, None] // 2) // step[:, None])
    if not np.array_equal(units.cpu().numpy(), step >> 8) or not np.array_equal(
        q @ d.T, actual.cpu().numpy()
    ):
        raise ValueError("integer expert differs")
    # Independent FP64 comparator on decoded source weights, no output quantization.
    a = x.astype(np.float64) / 128
    gg = a @ (g0.T / 2**24)
    uu = a @ (u0.T / 2**24)
    reference = (gg / (1 + np.exp(-gg)) * uu) @ (d0.T / 2**24)
    observed = actual.cpu().numpy().astype(np.float64) * units.cpu().numpy()[:, None] / den
    return {
        "matches": int(reference.size),
        "batch_invariant": True,
        "snr_db": 20 * math.log10(np.linalg.norm(reference) / np.linalg.norm(observed - reference)),
        "cos": float((reference * observed).sum() / (np.linalg.norm(reference) * np.linalg.norm(observed))),
    }


def main(pack):
    hot = Hot(matrix=True)
    print(json.dumps(hot.info), flush=True)
    with pack.open("rb") as f:
        f.seek(19086180352)
        layout = f.read(1203)
        if hashlib.sha256(layout).hexdigest() != LAYOUT:
            raise ValueError("wrong layout")
        for layer, digest in SAMPLES.items():
            _, gu, down, off, n = map(int, layout.splitlines()[layer + 1].split())
            f.seek(832569344 + off + n * 71)
            payload = f.read(n)
            if hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError("wrong expert")
            print(json.dumps({"layer": layer, "combined": audit_expert(payload, gu, down, hot)}), flush=True)
            pos = 0
            for name, kind, width in (("gate", gu, 2048), ("up", gu, 2048), ("down", down, 512)):
                length = {23: 136, 12: 144, 13: 176}[kind] * 4096
                stats = audit(payload[pos : pos + length], kind, width, hot)
                pos += length
                print(json.dumps({"layer": layer, "expert": 71, "role": name, **stats}), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
