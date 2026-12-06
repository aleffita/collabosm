#!/usr/bin/env python3
"""Install vLLM nightly (Qwen4 MoE support) and download Alefita/Qwen4-35B-A3B-Orca-W4A16-vLLM."""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

MODEL_REPO = "Alefita/Qwen4-35B-A3B-Orca-W4A16-vLLM"
MODEL_REV = "0bbc69a2d392ad35b9919a7bc704fda056514f91"
MODEL_DIR = "/content/models/qwen4-orca-w4a16-vllm"


def main() -> None:
    t0 = time.time()
    print("[gpu]", subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]
    ).decode().strip(), flush=True)

    print("[1/2] Installing vLLM nightly + hf_xet...", flush=True)
    subprocess.run(
        [
            "python3", "-m", "pip", "install", "--no-cache-dir", "--pre",
            "--extra-index-url", "https://wheels.vllm.ai/nightly",
            "vllm", "hf_xet",
        ],
        check=True,
    )
    import vllm  # noqa: PLC0415

    print("  vllm version:", vllm.__version__, flush=True)

    tok_file = Path("/content/.hf-token")
    if tok_file.is_file():
        os.environ["HF_TOKEN"] = tok_file.read_text(encoding="utf-8").strip()
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"

    print(f"[2/2] Downloading {MODEL_REPO}@{MODEL_REV[:12]} -> {MODEL_DIR}...", flush=True)
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    p = snapshot_download(repo_id=MODEL_REPO, revision=MODEL_REV, local_dir=MODEL_DIR, max_workers=8)
    print(f"  snapshot ready at {p} in {time.time() - t0:.1f}s", flush=True)
    if tok_file.is_file():
        tok_file.unlink(missing_ok=True)
        print("  removed /content/.hf-token", flush=True)


if __name__ == "__main__":
    main()
