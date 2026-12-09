#!/usr/bin/env python3
"""Start vLLM on loopback :8090 for Milestone 0 baseline, wait for /health, and run bench_vllm_m0.py."""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

MODEL_DIR = "/content/models/qwen4-orca-w4a16-vllm"
LOG_PATH = "/content/vllm_m0.log"


def main() -> None:
    cmd = [
        "vllm", "serve", MODEL_DIR,
        "--host", "127.0.0.1",
        "--port", "8090",
        "--served-model-name", "qwen4-35b-a3b-orca-w4a16",
        "--api-key", "sk-bench",
        "--trust-remote-code",
        "--engram-config", json.dumps({"cpu_offload": True}),
        "--max-model-len", "131072",
        "--max-num-seqs", "32",
        "--max-num-batched-tokens", "8192",
        "--gpu-memory-utilization", "0.92",
        "--enable-prefix-caching",
        "--limit-mm-per-prompt", json.dumps({"image": 40, "video": 4}),
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen4",
        "--reasoning-parser", "qwen4",
        "--speculative-config", json.dumps({
            "method": "mtp",
            "num_speculative_tokens": 1,
            "index_share_for_mtp_iteration": True,
        }),
    ]
    print("[vllm] launching:", " ".join(cmd), flush=True)
    with open(LOG_PATH, "wb") as log_fh:
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
    t0 = time.time()
    try:
        ready = False
        while time.time() - t0 < 900:
            if proc.poll() is not None:
                print(f"!! vllm exited early with rc={proc.returncode}", flush=True)
                break
            try:
                with urllib.request.urlopen("http://127.0.0.1:8090/health", timeout=5) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(5)
        if not ready:
            print("=== tail of vllm_m0.log ===", flush=True)
            lines = Path(LOG_PATH).read_text(encoding="utf-8", errors="replace").splitlines()
            print("\n".join(lines[-80:]), flush=True)
            sys.exit(1)

        print(f"[vllm] READY in {time.time() - t0:.1f}s! Running bench_vllm_m0.py...", flush=True)
        res = subprocess.run(["python3", "/content/bench_vllm_m0.py"], capture_output=True, text=True, check=True)
        Path("/content/bench_m0_result.json").write_text(res.stdout, encoding="utf-8")
        print(res.stdout, flush=True)
        if res.stderr:
            print("[stderr]", res.stderr, flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
