"""L4 hot tile A/B. Run on an isolated CUDA device with the Colab torch image."""

import json
import statistics

import numpy as np
import torch

from collabosm.oz_h32.device import Device


class Hot(Device):
    def check(self, values, measure=False):
        values = np.ascontiguousarray(values.reshape(-1, 32), dtype=np.int8)
        rows = len(values)
        if values.min() < -13 or values.max() > 13:
            raise ValueError("only K2/K3 signed codes")
        w = torch.as_tensor(values, device="cuda")
        pair = torch.empty((16, rows), dtype=torch.int32, device="cuda")
        single = torch.empty_like(pair[:8])
        desc = torch.empty(rows, dtype=torch.uint8, device="cuda")
        prepare = self.launcher("prepare", [w, pair, single, desc], rows, (rows + 3) // 4, 1)
        prepare()
        offsets = torch.empty((rows + 1) // 2, device="cuda", dtype=torch.uint8)
        centered = torch.empty_like(single)
        self.launcher("prepare_offset", [w, centered, offsets], rows, (rows + 3) // 4, 1)()
        i = np.arange(32)
        h = 1 - 2 * np.array([a.bit_count() % 2 for a in range(32)], dtype=np.int32)[i[:, None] & i]
        z = values.astype(np.int32) @ h
        good = (z.min(1) >= -128) & (z.max(1) <= 127)
        small = (z.min(1) >= -256) & (z.max(1) <= 255)
        a = np.bitwise_xor.reduce((values & 1) * i, axis=1)
        dc = z[:, 0] & 3
        if not np.array_equal(desc.cpu().numpy(), a + 32 * dc):
            raise ValueError("wrong Walsh descriptor")
        q = single.cpu().numpy().T.copy().view(np.int8).astype(np.int32)
        if not np.array_equal(z, 4 * q + dc[:, None] - 1 + h[a]):
            raise ValueError("wrong Walsh quotient")
        nibble = (
            ((offsets.cpu().numpy()[:, None] >> np.array([0, 4], np.uint8)) & 15)
            .ravel()[:rows]
            .astype(np.int32)
        )
        offset = (nibble & 1) + 64 * ((nibble >> 1) - 3)
        cq = centered.cpu().numpy().T.copy().view(np.int8).astype(np.int32)
        if nibble.max() > 13 or not np.array_equal(z, 2 * cq + offset[:, None]):
            raise ValueError("invalid centered quotient")
        embedded = centered.clone()
        self.launcher("embed", [embedded, offsets], rows, (rows + 127) // 128, 1)()
        stats = {
            "offset_histogram": np.bincount(nibble, minlength=14).tolist(),
            "rows": rows,
            "direct": int(good.sum()),
            "parity_only": int((small & ~good).sum()),
            "mod4_only": int((~small).sum()),
            "q_range": [int(q.min()), int(q.max())],
            "batches": {},
        }
        x = np.random.default_rng(20261216).integers(-128, 128, size=(32, 32), dtype=np.int8)
        x[0] = -128
        x[1] = 127
        acts = torch.as_tensor(x, device="cuda")
        expected = x.astype(np.int32) @ z.T
        for batch in [1, 4, 8, 16, 32] if measure else [32]:
            out = torch.empty((batch, rows), device="cuda", dtype=torch.int32)
            arms = [
                self.launcher(name, [cache, desc, acts, out], rows, (rows + 127) // 128, batch)
                for name, cache in (("pair", pair), ("single", single))
            ]
            arms.append(
                self.launcher("centered", [centered, offsets, acts, out], rows, (rows + 127) // 128, batch)
            )
            arms.append(self.launcher("embedded", [embedded, acts, out], rows, (rows + 127) // 128, batch))
            for run in arms:
                out.fill_(-2147483648)
                run()
                if not np.array_equal(out.cpu().numpy(), expected[:batch]):
                    raise ValueError("raw mismatch")
            entry = {"matches_per_arm": batch * rows}
            if measure:
                samples = [[], [], [], []]
                for r in range(8):
                    for j in ((r + i) % 4 for i in range(4)):
                        start, end = (
                            torch.cuda.Event(enable_timing=True),
                            torch.cuda.Event(enable_timing=True),
                        )
                        start.record()
                        for _ in range(25):
                            arms[j]()
                        end.record()
                        end.synchronize()
                        if r:
                            samples[j].append(round(start.elapsed_time(end) * 1000 / 25, 3))
                entry.update(
                    pair_us=samples[0],
                    embedded_us=samples[3],
                    ratio_embedded=statistics.median(samples[0]) / statistics.median(samples[3]),
                    centered_us=samples[2],
                    ratio_centered=statistics.median(samples[0]) / statistics.median(samples[2]),
                    single_us=samples[1],
                    ratio=statistics.median(samples[0]) / statistics.median(samples[1]),
                )
            stats["batches"][batch] = entry
        return stats


if __name__ == "__main__":
    hot = Hot()
    data = np.random.default_rng(20261216).integers(-13, 14, size=(65536, 32), dtype=np.int8)
    data[0, :] = -13
    data[1, :] = 13
    for j in range(32):
        data[j + 2, :] = 0
        data[j + 2, j] = 1
    print(json.dumps({"kernel": hot.info, "synthetic": hot.check(data, True)}))
