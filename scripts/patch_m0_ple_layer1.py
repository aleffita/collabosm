#!/usr/bin/env python3
"""Patch the 6 missing Layer 1 PLE projection/norm tensors into model-00001-of-00004.safetensors and push."""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file, save_file

MODEL_DIR = Path("/content/models/qwen4-orca-w4a16-vllm")
OUT_REPO = "Alefita/Qwen4-35B-A3B-Orca-W4A16-vLLM"
SHARD1 = "model-00001-of-00004.safetensors"

PLE_KEYS = [
    "model.language_model.layers.1.ple.conv1d.weight",
    "model.language_model.layers.1.ple.key_proj.weight",
    "model.language_model.layers.1.ple.value_proj.weight",
    "model.language_model.layers.1.ple.norm_conv.weight",
    "model.language_model.layers.1.ple.norm_key.weight",
    "model.language_model.layers.1.ple.norm_query.weight",
]


def main() -> None:
    tok_file = Path("/content/.hf-token")
    if tok_file.is_file():
        os.environ["HF_TOKEN"] = tok_file.read_text(encoding="utf-8").strip()

    idx_qwen = json.loads(Path(hf_hub_download("Qwen/Qwen4-35B-A3B", "model.safetensors.index.json")).read_text(encoding="utf-8"))
    need = sorted({idx_qwen["weight_map"][k] for k in PLE_KEYS})
    ref = {}
    for s in need:
        ref.update(load_file(hf_hub_download("Qwen/Qwen4-35B-A3B", s), device="cpu"))

    sd = load_file(str(MODEL_DIR / SHARD1), device="cpu")
    idx_out = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))
    added_bytes = 0
    for k in PLE_KEYS:
        v = ref[k].to(torch.bfloat16)
        sd[k] = v
        idx_out["weight_map"][k] = SHARD1
        added_bytes += v.numel() * v.element_size()
        print(f"  patched {k} {tuple(v.shape)} {v.dtype}", flush=True)

    # Also verify layer 3 QSA tensors against ref
    for k in (
        "model.language_model.layers.3.self_attn.q_norm.weight",
        "model.language_model.layers.3.self_attn.k_norm.weight",
        "model.language_model.layers.3.self_attn.indexer.q_layernorm.weight",
        "model.language_model.layers.3.self_attn.indexer.k_layernorm.weight",
        "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight",
    ):
        a = sd[k].float()
        b = ref[k].float() if k in ref else None
        if b is not None:
            cos = torch.nn.functional.cosine_similarity(a.flatten().unsqueeze(0), b.flatten().unsqueeze(0)).item()
            print(f"  verify {k}: cos={cos:+.4f}", flush=True)

    idx_out["metadata"]["total_size"] += added_bytes
    save_file(sd, str(MODEL_DIR / SHARD1))
    (MODEL_DIR / "model.safetensors.index.json").write_text(json.dumps(idx_out, indent=2), encoding="utf-8")
    print("  saved patched shard1 + index", flush=True)

    api = HfApi()
    api.upload_file(path_or_fileobj=str(MODEL_DIR / SHARD1), path_in_repo=SHARD1, repo_id=OUT_REPO, repo_type="model")
    api.upload_file(
        path_or_fileobj=str(MODEL_DIR / "model.safetensors.index.json"),
        path_in_repo="model.safetensors.index.json",
        repo_id=OUT_REPO,
        repo_type="model",
    )
    print(f"  pushed patched shard1 + index to {OUT_REPO}", flush=True)
    if tok_file.is_file():
        tok_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
