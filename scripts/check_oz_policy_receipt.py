"""Recompute the paired L4 policy results from individual lane receipts, offline."""

import argparse
import json
import math
import re
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "docs/evidence/oz-policy-l4-2026-12-16.json"
STANDARD = (1, 4, 8, 16, 32, 1)
SHORT = (1, 8, 16, 1)
CASES = {
    "vm": [(155, "count", STANDARD), (175, "mixed", STANDARD)],
    "wsl": [(22, "count", STANDARD)],
    "vm128_first": [(212, "mixed", SHORT)],
    "vm128_second": [(212, "mixed", SHORT)],
    "vm96_seed": [(251, "mixed", SHORT)] * 2,
}


def require(test, message):
    if not test:
        raise ValueError(message)


def check_burst(row, mode, workload, index, size, limit, seed=None):
    require((row["workload"], row["index"], row["c"]) == (workload, index, size), "wrong prompt block")
    require(row.get("seed") == seed, "wrong seed")
    require(row.get("thinking_temperature") == (None if seed is None else 0), "wrong thinking setting")
    lanes = row["requests"]
    require([lane["lane"] for lane in lanes] == list(range(size)), "missing or reordered lane")
    for item in lanes:
        require(0 < item["tokens"] <= limit, "completion outside cap")
        require(0 <= item["ttft"] <= item["elapsed"] <= row["seconds"], "bad time")
        require(re.fullmatch("[0-9a-f]{64}", item["sha256"]), "bad text digest")
    for key in ("ttft", "elapsed"):
        q = sorted(lane[key] for lane in lanes)[math.ceil(0.95 * size) - 1]
        require(q == row["p95_" + key], "bad percentile")
    # seconds stored to 4 decimals, output rate to 3. Test intersection of rounding intervals.
    n = sum(lane["tokens"] for lane in lanes)
    rate, wall = row["tok_s"], row["seconds"]
    require((wall - 0.00005) * (rate - 0.0005) <= n <= (wall + 0.00005) * (rate + 0.0005), "bad rate")
    if mode:
        w = row["windows"]
        require(w["mode"] == mode and w["segment_ends"] > 0, "missing mode trace")
        require(0 <= w["cuts_nonterminal"] <= w["cuts"] <= w["count"], "bad cuts")
        require(w["before"] >= w["after"] >= w["count"], "invalid window growth")
        require(w["before"] - w["after"] >= w["cuts"], "missing cut")
        if mode == 1:
            require(w["before"] == w["after"], "passive arm altered window")


def differences(x, y):
    return [
        sum(a["sha256"] != b["sha256"] for a, b in zip(i["requests"], j["requests"], strict=True))
        for i, j in zip(x, y, strict=True)
    ]


def summarize(rows):
    tokens = sum(lane["tokens"] for row in rows for lane in row["requests"])
    return {"tokens": tokens, "tok_s": round(tokens / sum(r["seconds"] for r in rows), 3)}


def verify(data):
    require(
        (data["limit"], data["vm128_limit"], data["vm96_limit"], data["temperature"]) == (64, 128, 96, 0),
        "wrong limits",
    )
    result = []
    for key, blocks in CASES.items():
        paired = data[key]
        start = 0
        seed = 61416 if key == "vm96_seed" else None
        limit = 96 if seed else 128 if key.startswith("vm128") else 64
        for index, work, seq in blocks:
            stop = start + len(seq)
            a, b = (paired[arm][start:stop] for arm in ("a", "b"))
            for mode, rows in enumerate((a, b), 1):
                require(len(rows) == len(seq), "incomplete burst sequence")
                for j, (row, n) in enumerate(zip(rows, seq, strict=True)):
                    check_burst(row, mode if key != "wsl" else None, work, index + j, n, limit, seed)
            diffs = differences(a, b)
            require(diffs == paired["mismatched_lanes_per_burst"][start:stop], "bad difference count")
            result.append(
                dict(
                    case=key,
                    workload=work,
                    first_burst=start,
                    a=summarize(a),
                    b=summarize(b),
                    lanes=sum(seq),
                    text_differences=sum(diffs),
                )
            )
            start = stop
        require(
            start == len(paired["a"]) == len(paired["b"]) == len(paired["mismatched_lanes_per_burst"]),
            "unexpected extra rows",
        )
    require(data["vm_return"]["excluded"] == "overlapping gateway request", "uncontrolled return")
    for arm in ("a", "b"):
        d = differences(data["vm128_first"][arm], data["vm128_second"][arm])
        require(d == data["vm128_replay_mismatched_lanes_per_burst"][arm], "bad repeat count")
        seeded = data["vm96_seed"][arm]
        e = differences(seeded[:4], seeded[4:])
        require(e == data["vm96_seed"]["repeat_mismatch"][arm], "bad seeded repeat count")
        result.append(dict(same_mode=arm, lanes=sum(SHORT), repeat128=sum(d), repeat96_seed=sum(e)))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path, nargs="?", default=DEFAULT)
    for item in verify(json.loads(parser.parse_args().receipt.read_text(encoding="utf-8"))):
        print(json.dumps(item))
