"""Matched text bursts over the managed local gateway. No prompts or completions are logged."""

import argparse
import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

BASE = "http://127.0.0.1:3020"


def status():
    with urllib.request.urlopen(BASE + "/control/status", timeout=10) as stream:
        return json.load(stream)


def burst(index, count, size, key):
    sync = Barrier(count + 1)

    def stream(lane):
        prompt = (
            f"{index:04d}-{lane:02d}. Output the first 100 positive integers one per line. "
            "Start with 1. No commentary."
        )
        payload = {
            "model": "Qwen4",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": size,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        req = urllib.request.Request(
            BASE + "/v1/chat/completions",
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
        "index": index,
        "c": count,
        "seconds": round(wall, 4),
        "tok_s": round(sum(r["tokens"] for r in rows) / wall, 3),
        "requests": rows,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--sizes", default="1,4,8,16,32,1")
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--offset", type=int, default=0)
    opts = p.parse_args()
    for index, n in enumerate(map(int, opts.sizes.split(",")), opts.offset):
        current = status()
        if (
            not 1 <= n <= 32
            or current["stage"] != "ready"
            or current["allocation"]["session"] != opts.session
        ):
            raise RuntimeError("unexpected session, stage or concurrency")
        print(json.dumps(burst(index, n, opts.tokens, current["local_key"])), flush=True)


if __name__ == "__main__":
    main()
