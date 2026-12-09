#!/usr/bin/env python3
"""Compare key layer 0 & layer 3 tensor stats between our converted model and Qwen/Qwen4-35B-A3B."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

ours = load_file("/content/models/qwen4-orca-w4a16-vllm/model-00001-of-00004.safetensors", device="cpu")
idx = json.loads(Path(hf_hub_download("Qwen/Qwen4-35B-A3B", "model.safetensors.index.json")).read_text(encoding="utf-8"))

check_keys = [
    "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
    "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight",
    "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
    "model.language_model.layers.0.linear_attn.A_log",
    "model.language_model.layers.0.linear_attn.dt_bias",
    "model.language_model.layers.0.linear_attn.norm.weight",
    "model.language_model.layers.0.linear_attn.in_proj_a.weight",
    "model.language_model.layers.0.linear_attn.in_proj_b.weight",
    "model.language_model.layers.0.linear_attn.conv1d.weight",
    "model.language_model.layers.1.ple.norm_key.weight",
    "model.language_model.layers.1.ple.conv1d.weight",
    "model.language_model.layers.3.self_attn.q_norm.weight",
    "model.language_model.layers.3.self_attn.k_norm.weight",
    "model.language_model.layers.3.self_attn.indexer.q_layernorm.weight",
    "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight",
]

shards = sorted({idx["weight_map"][k] for k in check_keys})
ref = {}
for s in shards:
    ref.update(load_file(hf_hub_download("Qwen/Qwen4-35B-A3B", s), device="cpu"))

for k in check_keys:
    a = ours[k].float()
    b = ref[k].float()
    cos = torch.nn.functional.cosine_similarity(a.flatten().unsqueeze(0), b.flatten().unsqueeze(0)).item()
    diff = (a - b).abs().mean().item()
    print(f"{k:72s} | cos={cos:+.4f} | mad={diff:.4f} | ours_m={a.mean():+.3f} ref_m={b.mean():+.3f}")
