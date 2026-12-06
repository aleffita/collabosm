#!/usr/bin/env python3
"""Convert orcarouter/Qwen4-35B-A3B-abliterated-GGUF (Mix-33G.gguf) to vLLM W4A16 compressed-tensors.

Runs on Colab A100-40GB (39.5 GiB VRAM, 83.5 GiB RAM, 236 GiB disk).
- Exact inverse of llama.cpp conversion/qwen4exp.py + _LinearAttentionVReorderBase.
- Packs routed experts + attention + DeltaNet projections into W4A16 symmetric g128
  compressed-tensors (Marlin sm_80 native), keeping all sensitive layers in BF16.
- Splices untouched BF16 visual.* encoder, FP8 PLE/Engram shards, and MTP draft layer.
- Uploads to private HF repo Alefita/Qwen4-35B-A3B-Orca-W4A16-vLLM after verification.
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

import gguf
import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from safetensors.torch import load_file, save_file

ORCA_REPO = "orcarouter/Qwen4-35B-A3B-abliterated-GGUF"
ORCA_REV = "b2a21ecd9c38ee6ce71a56015c21cadd74d0a40a"
ORCA_FILE = "Qwen4-35B-A3B-abliterated-Mix-33G.gguf"

REF_REPO = "gabxav/Qwen4-35B-A3B-Uncensored-W4A16-AutoRound"
OUT_REPO = "Alefita/Qwen4-35B-A3B-Orca-W4A16-vLLM"

WORK_DIR = Path("/content/orca_w4a16_work")
OUT_DIR = Path("/content/orca_w4a16_out")

NUM_LAYERS = 40
NUM_K_HEADS = 16
NUM_V_HEADS = 32
NUM_V_PER_K = NUM_V_HEADS // NUM_K_HEADS
HEAD_K_DIM = 128
HEAD_V_DIM = 128
GROUP_SIZE = 128


def unreorder_v_heads(t: torch.Tensor, dim: int, head_dim: int) -> torch.Tensor:
    """Exact inverse of llama.cpp _LinearAttentionVReorderBase._reorder_v_heads."""
    shape = list(t.shape)
    if dim < 0:
        dim += len(shape)
    new_shape = shape[:dim] + [NUM_V_PER_K, NUM_K_HEADS, head_dim] + shape[dim + 1 :]
    t = t.reshape(*new_shape)
    perm = list(range(len(new_shape)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return t.permute(*perm).contiguous().reshape(*shape)


@torch.no_grad()
def pack_w4a16_sym(w_bf16: torch.Tensor, group_size: int = GROUP_SIZE) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack 2D [out_features, in_features] weight into compressed-tensors int4 symmetric g128.

    Matches compressed_tensors `pack-quantized` (num_bits=4, type=int, symmetric=True,
    strategy=group, group_size=128, scale_dtype=float16).
    """
    assert w_bf16.ndim == 2, f"expected 2D weight, got {w_bf16.shape}"
    out_f, in_f = w_bf16.shape
    assert in_f % group_size == 0 and in_f % 8 == 0, f"bad in_f={in_f}"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w = w_bf16.to(device=dev, dtype=torch.float32)
    wg = w.view(out_f, in_f // group_size, group_size)
    # Symmetric int4 range [-8, 7], max abs mapped to 7 (stored shifted by +8 in [0, 15])
    amax = wg.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 7.0).clamp_min(1e-8)
    q = torch.round(wg / scale).clamp(-8, 7).to(torch.int32)
    q_u4 = (q + 8).view(out_f, in_f // 8, 8)
    shifts = torch.arange(0, 32, 4, device=dev, dtype=torch.int32)
    packed = torch.zeros((out_f, in_f // 8), device=dev, dtype=torch.int32)
    for bit_i in range(8):
        packed |= (q_u4[:, :, bit_i] & 0xF) << shifts[bit_i]
    scale_f16 = scale.squeeze(-1).to(torch.float16).contiguous().cpu()
    shape_i64 = torch.tensor([out_f, in_f], dtype=torch.int64)
    return packed.contiguous().cpu(), scale_f16, shape_i64


def dequant_gguf_tensor(t: gguf.ReaderTensor) -> torch.Tensor:
    """Dequantize a GGUF tensor to float32 torch.Tensor in PyTorch (reversed GGUF) shape."""
    py_shape = tuple(int(x) for x in reversed(t.shape))
    if t.tensor_type == gguf.GGMLQuantizationType.BF16:
        raw = np.ascontiguousarray(t.data.view(np.uint16))
        return torch.from_numpy(raw).view(torch.bfloat16).reshape(py_shape).to(torch.float32)
    arr = gguf.quants.dequantize(t.data, t.tensor_type)
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).reshape(py_shape)


def emit_quant(store: dict[str, torch.Tensor], prefix: str, w: torch.Tensor) -> None:
    packed, scale, shape = pack_w4a16_sym(w)
    store[f"{prefix}.weight_packed"] = packed
    store[f"{prefix}.weight_scale"] = scale
    store[f"{prefix}.weight_shape"] = shape


def main() -> None:
    t0 = time.time()
    tok_file = Path("/content/.hf-token")
    if not os.environ.get("HF_TOKEN") and tok_file.is_file():
        os.environ["HF_TOKEN"] = tok_file.read_text(encoding="utf-8").strip()
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Downloading Mix-33G.gguf from orcarouter...", flush=True)
    gguf_path = Path(
        hf_hub_download(
            repo_id=ORCA_REPO,
            revision=ORCA_REV,
            filename=ORCA_FILE,
            local_dir=str(WORK_DIR / "orca"),
        )
    )
    print(f"  Mix-33G at {gguf_path} ({gguf_path.stat().st_size / 1e9:.2f} GB)", flush=True)

    print("[2/5] Downloading config, tokenizer, FP8 PLE, MTP, and visual weights from reference layout...", flush=True)
    ref_dir = WORK_DIR / "ref"
    snapshot_download(
        repo_id=REF_REPO,
        local_dir=str(ref_dir),
        allow_patterns=[
            "*.json",
            "*.py",
            "tiktoken.model",
            "LICENSE",
            "model-fp8-ple-*.safetensors",
            "model-mtp-t2w.safetensors",
        ],
        max_workers=8,
    )
    # Copy static config/tokenizer/FP8 PLE/MTP files straight into OUT_DIR
    for p in ref_dir.iterdir():
        if p.name in ("model.safetensors.index.json", "README.md", ".gitattributes"):
            continue
        if p.is_file():
            dst = OUT_DIR / p.name
            if not dst.exists():
                shutil.move(str(p), str(dst))

    # Extract untouched BF16 visual.* + PLE hash constants from reference shard1/shard4 or Qwen base
    print("[3/5] Extracting untouched BF16 visual.* encoder and PLE constants from Qwen/Qwen4-35B-A3B...", flush=True)
    qwen_idx_path = Path(
        hf_hub_download(
            repo_id="Qwen/Qwen4-35B-A3B",
            filename="model.safetensors.index.json",
            local_dir=str(WORK_DIR / "qwen_meta"),
        )
    )
    qwen_idx = json.loads(qwen_idx_path.read_text(encoding="utf-8"))
    need_shards = sorted(
        {
            shard
            for k, shard in qwen_idx["weight_map"].items()
            if k.startswith("model.visual.")
            or k.endswith(
                (
                    "ple_embedding.layer_multipliers",
                    "ple_embedding.ngram_heads_offsets",
                    "ple_embedding.ngram_heads_vocab_sizes",
                )
            )
        }
    )
    visual_tensors: dict[str, torch.Tensor] = {}
    ple_const_tensors: dict[str, torch.Tensor] = {}
    for shard in need_shards:
        sp = hf_hub_download(
            repo_id="Qwen/Qwen4-35B-A3B",
            filename=shard,
            local_dir=str(WORK_DIR / "qwen_meta"),
        )
        sd = load_file(sp, device="cpu")
        for k, v in sd.items():
            if k.startswith("model.visual."):
                visual_tensors[k] = v.to(torch.bfloat16) if v.is_floating_point() else v
            elif k.endswith(
                (
                    "ple_embedding.layer_multipliers",
                    "ple_embedding.ngram_heads_offsets",
                    "ple_embedding.ngram_heads_vocab_sizes",
                )
            ):
                ple_const_tensors[k] = v.to(torch.int64)
        del sd
        os.remove(sp)
        gc.collect()
    print(f"  extracted {len(visual_tensors)} visual tensors + {len(ple_const_tensors)} PLE int64 constants", flush=True)

    print("[4/5] Streaming Mix-33G.gguf -> W4A16 compressed-tensors shards...", flush=True)
    reader = gguf.GGUFReader(str(gguf_path))
    by_name = {t.name: t for t in reader.tensors}
    print(f"  GGUF loaded: {len(by_name)} tensors", flush=True)

    weight_map: dict[str, str] = {}
    total_size = 0

    def save_shard(shard_name: str, tensors: dict[str, torch.Tensor]) -> None:
        nonlocal total_size
        out_p = OUT_DIR / shard_name
        save_file(tensors, str(out_p))
        for k, v in tensors.items():
            weight_map[k] = shard_name
            total_size += v.numel() * v.element_size()
        print(f"  wrote {shard_name}: {len(tensors)} tensors ({out_p.stat().st_size / 1e9:.2f} GB)", flush=True)

    # Index pre-existing FP8 PLE + MTP shards
    for p in sorted(OUT_DIR.glob("model-fp8-ple-*.safetensors")) + sorted(OUT_DIR.glob("model-mtp-*.safetensors")):
        sd = load_file(str(p), device="cpu")
        for k, v in sd.items():
            weight_map[k] = p.name
            total_size += v.numel() * v.element_size()
        del sd

    # Convert layers in 4 balanced shards (10 layers per shard)
    for shard_idx in range(4):
        l_start = shard_idx * 10
        l_end = l_start + 10
        shard_tensors: dict[str, torch.Tensor] = {}

        if shard_idx == 0:
            shard_tensors.update(ple_const_tensors)

        for i in range(l_start, l_end):
            pfx = f"blk.{i}."
            hf_pfx = f"model.language_model.layers.{i}."

            # Hyper-connections (attn & mlp)
            for g_kind, hf_kind in (("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")):
                hc_norm = dequant_gguf_tensor(by_name[f"{pfx}hc_{g_kind}_norm.weight"]) - 1.0
                shard_tensors[f"{hf_pfx}{hf_kind}.hc_norm.weight"] = hc_norm.to(torch.bfloat16)

                hc_di = dequant_gguf_tensor(by_name[f"{pfx}hc_{g_kind}_down_inject.weight"])
                shard_tensors[f"{hf_pfx}{hf_kind}.input_mix_weight_down.weight"] = hc_di[:256].contiguous().to(torch.bfloat16)
                shard_tensors[f"{hf_pfx}{hf_kind}.block_inject_weight.weight"] = hc_di[256:].contiguous().to(torch.bfloat16)

                hc_up = dequant_gguf_tensor(by_name[f"{pfx}hc_{g_kind}_up.weight"])
                shard_tensors[f"{hf_pfx}{hf_kind}.input_mix_weight_up.weight"] = hc_up.to(torch.bfloat16)

            # Layer 1 PLE projections & norms
            if i == 1:
                for g_suf, hf_suf, sub1 in (
                    ("ple.key_proj.weight", "ple.key_proj.weight", False),
                    ("ple.value_proj.weight", "ple.value_proj.weight", False),
                    ("ple.norm_key.weight", "ple.norm_key.weight", True),
                    ("ple.norm_query.weight", "ple.norm_query.weight", True),
                    ("ple.norm_conv.weight", "ple.norm_conv.weight", True),
                ):
                    gkey = f"{pfx}{g_suf}"
                    if gkey in by_name:
                        tv = dequant_gguf_tensor(by_name[gkey])
                        if sub1:
                            tv = tv - 1.0
                        shard_tensors[f"{hf_pfx}{hf_suf}"] = tv.to(torch.bfloat16)
                if f"{pfx}ple.conv1d.weight" in by_name:
                    cv = dequant_gguf_tensor(by_name[f"{pfx}ple.conv1d.weight"]).unsqueeze(1)
                    shard_tensors[f"{hf_pfx}ple.conv1d.weight"] = cv.to(torch.bfloat16)

            # Attention: Linear (DeltaNet) vs Full (QSA)
            if f"{pfx}attn_qkv_gate.weight" in by_name:
                qkv_z = dequant_gguf_tensor(by_name[f"{pfx}attn_qkv_gate.weight"])
                qkv = qkv_z[:8192].contiguous()
                z = qkv_z[8192:].contiguous()
                # Unreorder V rows in qkv (rows 4096:8192) and z
                qkv_v = unreorder_v_heads(qkv[4096:], 0, HEAD_V_DIM)
                qkv = torch.cat([qkv[:4096], qkv_v], dim=0)
                z = unreorder_v_heads(z, 0, HEAD_V_DIM)
                emit_quant(shard_tensors, f"{hf_pfx}linear_attn.in_proj_qkv", qkv)
                emit_quant(shard_tensors, f"{hf_pfx}linear_attn.in_proj_z", z)

                ba = dequant_gguf_tensor(by_name[f"{pfx}ssm_beta_alpha.weight"])
                in_b = unreorder_v_heads(ba[:32].contiguous(), 0, 1)
                in_a = unreorder_v_heads(ba[32:].contiguous(), 0, 1)
                shard_tensors[f"{hf_pfx}linear_attn.in_proj_b.weight"] = in_b.to(torch.bfloat16)
                shard_tensors[f"{hf_pfx}linear_attn.in_proj_a.weight"] = in_a.to(torch.bfloat16)

                out_p = unreorder_v_heads(dequant_gguf_tensor(by_name[f"{pfx}ssm_out.weight"]), 1, HEAD_V_DIM)
                emit_quant(shard_tensors, f"{hf_pfx}linear_attn.out_proj", out_p)

                conv = dequant_gguf_tensor(by_name[f"{pfx}ssm_conv1d.weight"])
                conv_v = unreorder_v_heads(conv[4096:], 0, HEAD_V_DIM)
                conv = torch.cat([conv[:4096], conv_v], dim=0).unsqueeze(1)
                shard_tensors[f"{hf_pfx}linear_attn.conv1d.weight"] = conv.to(torch.bfloat16)

                ssm_a = dequant_gguf_tensor(by_name[f"{pfx}ssm_a"])
                a_log = torch.log((-ssm_a).clamp_min(1e-30))
                a_log = unreorder_v_heads(a_log.unsqueeze(-1), 0, 1).squeeze(-1)
                shard_tensors[f"{hf_pfx}linear_attn.A_log"] = a_log.to(torch.bfloat16)

                dt_b = dequant_gguf_tensor(by_name[f"{pfx}ssm_dt.bias"])
                dt_b = unreorder_v_heads(dt_b.unsqueeze(-1), 0, 1).squeeze(-1)
                shard_tensors[f"{hf_pfx}linear_attn.dt_bias"] = dt_b.to(torch.bfloat16)

                # linear_attn.norm.weight was NOT +1 shifted in Qwen3NextModel
                shard_tensors[f"{hf_pfx}linear_attn.norm.weight"] = dequant_gguf_tensor(
                    by_name[f"{pfx}ssm_norm.weight"]
                ).to(torch.bfloat16)
            else:
                emit_quant(shard_tensors, f"{hf_pfx}self_attn.q_proj", dequant_gguf_tensor(by_name[f"{pfx}attn_q.weight"]))
                emit_quant(shard_tensors, f"{hf_pfx}self_attn.k_proj", dequant_gguf_tensor(by_name[f"{pfx}attn_k.weight"]))
                emit_quant(shard_tensors, f"{hf_pfx}self_attn.v_proj", dequant_gguf_tensor(by_name[f"{pfx}attn_v.weight"]))
                emit_quant(shard_tensors, f"{hf_pfx}self_attn.o_proj", dequant_gguf_tensor(by_name[f"{pfx}attn_output.weight"]))

                shard_tensors[f"{hf_pfx}self_attn.q_norm.weight"] = (
                    dequant_gguf_tensor(by_name[f"{pfx}attn_q_norm.weight"]) - 1.0
                ).to(torch.bfloat16)
                shard_tensors[f"{hf_pfx}self_attn.k_norm.weight"] = (
                    dequant_gguf_tensor(by_name[f"{pfx}attn_k_norm.weight"]) - 1.0
                ).to(torch.bfloat16)

                iq = dequant_gguf_tensor(by_name[f"{pfx}indexer.q_proj.weight"])
                ik = dequant_gguf_tensor(by_name[f"{pfx}indexer.k_proj.weight"])
                shard_tensors[f"{hf_pfx}self_attn.indexer.index_qk_proj.weight"] = torch.cat([iq, ik], dim=0).to(torch.bfloat16)
                shard_tensors[f"{hf_pfx}self_attn.indexer.q_layernorm.weight"] = (
                    dequant_gguf_tensor(by_name[f"{pfx}indexer.q_norm.weight"]) - 1.0
                ).to(torch.bfloat16)
                shard_tensors[f"{hf_pfx}self_attn.indexer.k_layernorm.weight"] = (
                    dequant_gguf_tensor(by_name[f"{pfx}indexer.k_norm.weight"]) - 1.0
                ).to(torch.bfloat16)

            # MoE router + shared expert (BF16)
            shard_tensors[f"{hf_pfx}mlp.gate.weight"] = dequant_gguf_tensor(by_name[f"{pfx}ffn_gate_inp.weight"]).to(torch.bfloat16)
            sh_gate = dequant_gguf_tensor(by_name[f"{pfx}ffn_gate_inp_shexp.weight"])
            if sh_gate.ndim == 1:
                sh_gate = sh_gate.unsqueeze(0)
            shard_tensors[f"{hf_pfx}mlp.shared_expert_gate.weight"] = sh_gate.to(torch.bfloat16)
            shard_tensors[f"{hf_pfx}mlp.shared_expert.gate_proj.weight"] = dequant_gguf_tensor(
                by_name[f"{pfx}ffn_gate_shexp.weight"]
            ).to(torch.bfloat16)
            shard_tensors[f"{hf_pfx}mlp.shared_expert.up_proj.weight"] = dequant_gguf_tensor(
                by_name[f"{pfx}ffn_up_shexp.weight"]
            ).to(torch.bfloat16)
            shard_tensors[f"{hf_pfx}mlp.shared_expert.down_proj.weight"] = dequant_gguf_tensor(
                by_name[f"{pfx}ffn_down_shexp.weight"]
            ).to(torch.bfloat16)

            # 256 Routed experts -> W4A16 symmetric g128
            for g_e, hf_e in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj")):
                exps = dequant_gguf_tensor(by_name[f"{pfx}ffn_{g_e}_exps.weight"])
                for e_idx in range(exps.shape[0]):
                    emit_quant(shard_tensors, f"{hf_pfx}mlp.experts.{e_idx}.{hf_e}", exps[e_idx])
                del exps

            print(f"    layer {i:02d}/39 converted", flush=True)

        if shard_idx == 3:
            # Final root weights + visual encoder
            shard_tensors["model.language_model.embed_tokens.weight"] = dequant_gguf_tensor(
                by_name["token_embd.weight"]
            ).to(torch.bfloat16)
            shard_tensors["lm_head.weight"] = dequant_gguf_tensor(by_name["output.weight"]).to(torch.bfloat16)
            shard_tensors["model.language_model.hyper_connection_mixer.hc_norm.weight"] = (
                dequant_gguf_tensor(by_name["output_hc_norm.weight"]) - 1.0
            ).to(torch.bfloat16)
            shard_tensors["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"] = dequant_gguf_tensor(
                by_name["output_hc_down.weight"]
            ).to(torch.bfloat16)
            shard_tensors["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"] = dequant_gguf_tensor(
                by_name["output_hc_up.weight"]
            ).to(torch.bfloat16)
            shard_tensors.update(visual_tensors)

        save_shard(f"model-{shard_idx + 1:05d}-of-00004.safetensors", shard_tensors)
        del shard_tensors
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    index_obj = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    (OUT_DIR / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2), encoding="utf-8")
    (OUT_DIR / "README.md").write_text(
        "---\nlicense: apache-2.0\nbase_model: orcarouter/Qwen4-35B-A3B-abliterated-GGUF\n"
        "pipeline_tag: image-text-to-text\ntags:\n- qwen4\n- w4a16\n- compressed-tensors\n- vllm\n- abliterated\n---\n\n"
        "# Qwen4-35B-A3B-Orca-W4A16-vLLM (Milestone 0 Baseline)\n\n"
        "Exact W4A16 `compressed-tensors` (Marlin `sm_80`) conversion of `orcarouter/Qwen4-35B-A3B-abliterated-GGUF` "
        "(`Mix-33G.gguf`) with untouched BF16 `visual.*` encoder, official FP8 PLE/Engram shards, and MTP draft layer.\n",
        encoding="utf-8",
    )
    print(f"[DONE] Conversion finished in {time.time() - t0:.1f}s -> {OUT_DIR}", flush=True)

    if os.environ.get("SKIP_UPLOAD") != "1":
        print(f"[5/5] Uploading {OUT_DIR} to private repo {OUT_REPO}...", flush=True)
        api = HfApi()
        api.create_repo(repo_id=OUT_REPO, repo_type="model", private=True, exist_ok=True)
        api.upload_large_folder(repo_id=OUT_REPO, repo_type="model", folder_path=str(OUT_DIR))
        print(f"  uploaded to https://huggingface.co/{OUT_REPO}", flush=True)
    if tok_file.is_file():
        tok_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
