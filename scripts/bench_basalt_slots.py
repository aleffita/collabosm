"""Matched text bursts over the managed local gateway. No prompts or completions are logged."""

import argparse
import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

BASE = "http://127.0.0.1:3020"


def status():
    with urllib.request.urlopen(BASE + "/control/status", timeout=10) as stream:
        return json.load(stream)


def burst(index, count, size, key, workload="count", base=BASE, seed=None):
    sync = Barrier(count + 1)

    def stream(lane):
        prompt = (
            f"{index:04d}-{lane:02d}. Output the first 100 positive integers one per line. "
            "Start with 1. No commentary."
        )
        if workload == "mixed":
            x = 100 + index * 7 + lane
            variants = [
                f"Find the least prime exceeding {x * x} and explain how you verified it step by step.",
                f"Write a short dialogue in Portuguese between two sailors navigating {x} miles of ice.",
                f"Prove that every graph with {x} vertices has two with equal degree. Include edge cases.",
                f"Provide a careful derivation of the first ten digits of sqrt({x}) by long division.",
            ]
            prompt = variants[lane % len(variants)]
        payload = {
            "model": "Qwen4",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": size,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if seed is not None:
            payload.update(seed=seed, thinking_temperature=0)
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
        )
        sync.wait(timeout=25)
        start = time.monotonic()
        first = None
        pieces = []
        tokens = None
        with urllib.request.urlopen(req, timeout=200) as response:
            for raw in response:
                if not raw.startswith(b"data:") or raw[5:].strip() == b"[DONE]":
                    continue
                obj = json.loads(raw[5:])
                if obj.get("usage"):
                    tokens = obj["usage"]["completion_tokens"]
                for choice in obj.get("choices", []):
                    delta = choice.get("delta", {})
                    text = delta.get("content") or delta.get("reasoning_content") or ""
                    if text:
                        if first is None:
                            first = time.monotonic() - start
                        pieces.append(text)
        if not tokens or first is None:
            raise RuntimeError("missing usage or text")
        return {
            "lane": lane,
            "tokens": tokens,
            "ttft": round(first, 4),
            "elapsed": round(time.monotonic() - start, 4),
            "sha256": hashlib.sha256("".join(pieces).encode()).hexdigest(),
        }

    with ThreadPoolExecutor(max_workers=count) as pool:
        results = [pool.submit(stream, i) for i in range(count)]
        start = time.monotonic()
        sync.wait(timeout=25)
        rows = [r.result() for r in results]
        wall = time.monotonic() - start
    return {
        **({"seed": seed, "thinking_temperature": 0} if seed is not None else {}),
        "workload": workload,
        "index": index,
        "c": count,
        "seconds": round(wall, 4),
        "tok_s": round(sum(r["tokens"] for r in rows) / wall, 3),
        "requests": rows,
    }


def main():
    p = argparse.ArgumentParser()
    route = p.add_mutually_exclusive_group(required=True)
    route.add_argument("--session")
    route.add_argument(
        "--vm-mode", type=int, choices=(1, 2), help="Owned VM loopback only, verify active policy mode"
    )
    p.add_argument("--sizes", default="1,4,8,16,32,1")
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--seed", type=int, help="Also pin the draft RNG and thinking temperature")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--workload", choices=["mixed", "count"], default="count")
    opts = p.parse_args()
    for index, n in enumerate(map(int, opts.sizes.split(",")), opts.offset):
        if opts.vm_mode:
            # Run within the selected VM. The normal local service credential
            # remains in this process and never enters the benchmark output.
            if not 1 <= n <= 32:
                raise ValueError("bad batch size")
            endpoint = "http://127.0.0.1:8090"
            trace = Path("/content/oz-window.tsv")
            start = trace.stat().st_size if trace.exists() else 0
            data = burst(
                index,
                n,
                opts.tokens,
                Path("/content/api-key.txt").read_text().strip(),
                opts.workload,
                endpoint,
                opts.seed,
            )
            with trace.open("rb") as f:
                f.seek(start)
                records = [tuple(map(int, line.split())) for line in f]
            if not records or any(len(r) != 9 or r[0] != opts.vm_mode for r in records):
                raise ValueError("trace mode mismatch")
            # An HTTP response can span more than one engine segment, or
            # include prefill output outside batch_round. Preserve both counts.
            if not any(r[8] for r in records):
                raise ValueError("trace without a completed segment")
            data["windows"] = dict(
                mode=opts.vm_mode,
                count=len(records),
                segment_ends=sum(r[8] for r in records),
                lone=sum(r[7] for r in records),
                before=sum(r[3] for r in records),
                after=sum(r[4] for r in records),
                accepted=sum(r[5] for r in records),
                emitted=sum(r[6] for r in records),
                cuts=sum(r[3] > r[4] for r in records),
                cuts_nonterminal=sum(r[3] > r[4] and not r[8] for r in records),
            )
            print(json.dumps(data), flush=True)
            continue
        current = status()
        if (
            not 1 <= n <= 32
            or current["stage"] != "ready"
            or current["allocation"]["session"] != opts.session
        ):
            raise RuntimeError("unexpected session, stage or concurrency")
        print(
            json.dumps(burst(index, n, opts.tokens, current["local_key"], opts.workload, seed=opts.seed)),
            flush=True,
        )


if __name__ == "__main__":
    main()
