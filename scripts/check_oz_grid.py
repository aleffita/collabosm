"""A/B the exact constrained integer peak solver on untouched Mix33G expert bytes."""

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from check_oz_matrix import LAYOUT, SAMPLES, Hot, audit_expert

from collabosm.oz_h32.exact import optimal, quantize, walsh
from collabosm.oz_h32.grid import Grid


def compare(payload, gu, down, hot, solver):
    fits = []

    def fit(w, k):
        ref, original = quantize(w, k)
        limit = original
        start = time.monotonic()
        q, peak = solver(w, k)
        duration = time.monotonic() - start
        if solver.headroom:
            limit = np.full_like(limit, (2**63 - 1) // (9 * 64 * 265408))
        if (peak > limit).any():
            raise ValueError("peak grew")
        u = walsh(w)
        for i in range(0, len(w), 257):
            oracle, gain = optimal(u[i], 13, peak_limit=limit[i])
            if gain != peak[i] or not np.array_equal(q[i], oracle):
                raise ValueError("solver mismatch")

        # The exact score checks below use the conservative bound 128*max|residual|^2
        # and wide Python integer arithmetic outside its safe int64 range.
        def loss(words, gains):
            residual = 130 * u - 9 * gains[:, None] * words
            if 128 * int(np.abs(residual).max()) ** 2 >= 2**63:
                return np.array([sum(v * v for v in row) for row in residual.tolist()], dtype=object)
            return (residual * residual).sum(axis=1)

        a, b = loss(ref, original), loss(q, peak)
        if np.any(b > a):
            raise ValueError("worse tile")
        fits.append(
            dict(
                blocks=len(w),
                peak_max=int(peak.max()),
                larger_than_original=int((peak > original).sum()),
                headroom=solver.headroom,
                improved=int((b < a).sum()),
                matches_oracle=len(range(0, len(w), 257)),
                gain_db=10 * math.log10(sum(map(int, a)) / sum(map(int, b))),
                grid_s=duration,
                sha256=hashlib.sha256(q.tobytes() + peak.tobytes()).hexdigest(),
            )
        )
        return q, peak

    # audit_expert replays the solver on the CPU to form the independent reconstruction.
    before = audit_expert(payload, gu, down, hot)
    after = audit_expert(payload, gu, down, hot, fit)
    if [s["sha256"] for s in fits[:3]] != [s["sha256"] for s in fits[3:]]:
        raise ValueError("nonrepeatable pack")
    return dict(before=before, after=after, gate_up_down=fits[:3])


def main(pack, library, headroom):
    solver = Grid(library, headroom=headroom)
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
            print(
                json.dumps(
                    {
                        "layer": layer,
                        "expert": 71,
                        "sha256": digest,
                        **compare(payload, gu, down, hot, solver),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), "--headroom" in sys.argv[3:])
