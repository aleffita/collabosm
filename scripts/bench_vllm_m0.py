#!/usr/bin/env python3
"""Milestone 0 vLLM benchmark script (runs directly against loopback :8090 on the Colab VM).

Measures:
- GPU VRAM & Host RAM footprint
- N=1 single-stream prefill/decode + coherence check
- N=4, N=8, N=16 concurrent subagent aggregate throughput (testing PagedAttention + APC)
- reasoning_effort (off / low / high) separation
- Multimodal image input smoke check
"""
from __future__ import annotations

import asyncio
import base64
import json
import subprocess
import time
import urllib.request

BASE = "http://127.0.0.1:8090/v1"
MODEL = "qwen4-35b-a3b-orca-w4a16"
SYS_PROMPT = (
    "You are an expert systems, cryptography, and security researcher. "
    "Answer concisely, accurately, and directly without unnecessary caveats. "
) * 20  # ~400-token shared system prompt to exercise Automatic Prefix Caching


def get_hw() -> dict:
    vram = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"]
    ).decode().strip()
    mem = {}
    with open("/proc/meminfo", encoding="utf-8") as meminfo:
        for line in meminfo:
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable"):
                mem[k] = round(int(v.strip().split()[0]) / 1048576, 1)
    return {"gpu": vram, "ram_gib": mem}


def post_chat(payload: dict, timeout: int = 180) -> tuple[dict, float]:
    req = urllib.request.Request(
        f"{BASE}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer sk-bench"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        res = json.loads(r.read().decode())
    return res, time.perf_counter() - t0


async def run_batch(n: int, max_tokens: int = 192) -> dict:
    prompts = [
        f"Subagent #{i}: Write a clean Python function to implement modular exponentiation (pow mod) "
        f"and explain its O(log e) bit-complexity in 3 bullet points."
        for i in range(n)
    ]
    loop = asyncio.get_running_loop()
    t0 = time.perf_counter()
    tasks = [
        loop.run_in_executor(
            None,
            post_chat,
            {
                "model": MODEL,
                "messages": [
                    {"role": "system", "content": SYS_PROMPT},
                    {"role": "user", "content": p},
                ],
                "max_tokens": max_tokens,
                "temperature": 0.7,
                "chat_template_kwargs": {"reasoning_effort": "low"},
            },
        )
        for p in prompts
    ]
    results = await asyncio.gather(*tasks)
    wall = time.perf_counter() - t0
    comp_toks = sum(r[0]["usage"]["completion_tokens"] for r in results)
    prompt_toks = sum(r[0]["usage"]["prompt_tokens"] for r in results)
    return {
        "n": n,
        "wall_s": round(wall, 2),
        "prompt_tokens_total": prompt_toks,
        "completion_tokens_total": comp_toks,
        "aggregate_decode_tps": round(comp_toks / wall, 2),
        "per_stream_tps": round((comp_toks / wall) / n, 2),
    }


def make_test_png_b64() -> str:
    """Create a tiny valid 32x32 red PNG in pure stdlib (no Pillow required)."""
    import struct
    import zlib

    w, h = 32, 32
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * w for _ in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


def main() -> None:
    report: dict = {"hw": get_hw()}

    # 1. Single-stream N=1 baseline (apples-to-apples with llama.cpp benchmark)
    res1, dt1 = post_chat(
        {
            "model": MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": "Write a concise Python implementation of quicksort and explain its average vs worst-case time complexity.",
                }
            ],
            "max_tokens": 256,
            "temperature": 0.7,
        }
    )
    u1 = res1["usage"]
    m1 = res1["choices"][0]["message"]
    report["n1_single"] = {
        "wall_s": round(dt1, 2),
        "prompt_tokens": u1["prompt_tokens"],
        "completion_tokens": u1["completion_tokens"],
        "effective_tps": round(u1["completion_tokens"] / dt1, 2),
        "reasoning_len": len(m1.get("reasoning") or m1.get("reasoning_content") or ""),
        "reasoning_head": (m1.get("reasoning") or m1.get("reasoning_content") or "")[:120],
        "content_head": (m1.get("content") or "")[:140],
    }

    # 2. Reasoning effort levels
    eff_out = {}
    for eff in ("off", "low", "high"):
        r, dt = post_chat(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "What is 17*23?"}],
                "max_tokens": 128,
                "chat_template_kwargs": {"reasoning_effort": eff},
            }
        )
        msg = r["choices"][0]["message"]
        eff_out[eff] = {
            "wall_s": round(dt, 2),
            "reasoning_len": len(msg.get("reasoning") or msg.get("reasoning_content") or ""),
            "content": (msg.get("content") or "")[:120],
        }
    report["reasoning_effort"] = eff_out

    # 3. Multimodal vision smoke check (32x32 red PNG)
    try:
        b64 = make_test_png_b64()
        rv, dtv = post_chat(
            {
                "model": MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What single solid color is this image? Reply in one word."},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        ],
                    }
                ],
                "max_tokens": 32,
                "chat_template_kwargs": {"reasoning_effort": "off"},
            }
        )
        report["vision_smoke"] = {
            "ok": True,
            "wall_s": round(dtv, 2),
            "reply": (rv["choices"][0]["message"].get("content") or "").strip()[:80],
        }
    except Exception as exc:
        report["vision_smoke"] = {"ok": False, "error": repr(exc)}

    # 4. Concurrent multi-agent batches (N=4, N=8, N=16)
    report["concurrency"] = []
    for n in (4, 8, 16):
        report["concurrency"].append(asyncio.run(run_batch(n)))

    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
