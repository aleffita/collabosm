"""Recipe registry (recipes.json): validation, 614K-1M overrides, and VM launch env."""

from __future__ import annotations

import json
import os
import re
import shlex
from math import isfinite
from pathlib import Path
from typing import Any

from collabosm.config import resolve_recipes_path

STATUSES = ("verified", "unmeasured", "placeholder")
LLAMA_ENGINES = ("llamacpp", "ik-llama")
ENGINES = ("exl3", "strata", "maya", "strata-orca", "basalt-qwen4", *LLAMA_ENGINES, "vllm")
LLAMA_KV_TYPES = ("f16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl")
LLAMA_ARG_TOKEN = re.compile(r"^[\w.=:,/@+\-]+$")
DEFAULT_RECIPE = "l4/qwen4-35b-a3b-orca-33g"
ENV_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")
GATES = ("none", "hf")
DRAFTINGS = ("dflash2", "mtp", "off")
ORCA_DRAFTINGS = ("dflash2", "off")

MIN_CONTEXT_FLOOR = 614224
MAX_CONTEXT_CEIL = 1048576

VM_EXTRA = (
    "COLLABOSM_PROFILE_ID",
    "COLLABOSM_TRANSPORT",
    "COLLABOSM_PUBLIC_TUNNEL",
    "RUNTIME",
    "PORT",
    "TUNNEL_TOKEN",
    "PUBLIC_URL",
    "THINKING_DEFAULT",
    "MAX_NEW_TOKENS",
    "IMAGE_URLS",
    "MAX_IMAGE_BYTES",
    "MAX_IMAGES",
    "HF_HUB_DISABLE_XET",
    "HF_ENDPOINT",
    "STRATA_CONTEXT",
    "STRATA_KV",
    "STRATA_KV_RESIDENT",
    "STRATA_PLE_IO",
    "STRATA_RESIDENT_BUDGET_GIB",
    "STRATA_DRAFTING",
    "STRATA_ENGINE_ARGS",
    "STRATA_VISION",
    "STRATA_ENGINE_SOURCE",
    "STRATA_ENGINE_VARIANT",
    "STRATA_RELEASE_REPO",
    "STRATA_RELEASE_TAG",
    "STRATA_RELEASE_TARGET",
    "STRATA_RELEASE_URL",
    "STRATA_RELEASE_SHA256",
    "STRATA_ROPE_SCALING",
    "STRATA_ROPE_SCALE",
    "STRATA_YARN_ORIG_CTX",
    "STRATA_KV_PREFETCH",
    "STRATA_QSA_ROWS",
    "STRATA_BF16_TC",
    "CACHE_SIZE",
    "CACHE_QUANT",
    "YARN_FACTOR",
    "VISION",
    "CONCURRENCY",
    "MAYA_CONTEXT",
    "MAYA_RESERVE_MB",
    "LLAMA_CONTEXT",
    "LLAMA_KV",
    "LLAMA_DRAFTING",
    "LLAMA_VISION",
    "LLAMA_MMPROJ_REPO",
    "LLAMA_MMPROJ_REVISION",
    "LLAMA_MMPROJ_FILE",
    "LLAMA_ENGINE_ARGS",
    "LLAMA_ENGINE_SOURCE",
    "BASALT_DISK_CACHE_MIB",
    "BASALT_MAX_RUNNING",
    "BASALT_SPEC",
    "VLLM_CONTEXT",
    "VLLM_MAX_NUM_SEQS",
    "VLLM_MAX_BATCHED_TOKENS",
    "VLLM_LONG_PREFILL_THRESHOLD",
    "VLLM_GPU_MEM_UTIL",
    "VLLM_KV_DTYPE",
    "VLLM_KV_CACHE_LAYOUT",
    "VLLM_DRAFTING",
    "VLLM_ENGRAM_CONFIG",
    "VLLM_LIMIT_MM",
    "VLLM_TOOL_PARSER",
    "VLLM_REASONING_PARSER",
    "VLLM_SPEC_CONFIG",
    "VLLM_NIGHTLY",
    "VLLM_EXTRA_ARGS",
    "VLLM_EXTRA_ARGV",
    "VLLM_MM_PROCESSOR_KWARGS",
    "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB",
    "PYTORCH_ALLOC_CONF",
    "STRATA_QWEN4_DRAFTING",
    "STRATA_QWEN4_SPEC",
    "STRATA_QWEN4_PARALLEL_SLOTS",
    "STRATA_QWEN4_KV_RESIDENT",
    "STRATA_QWEN4_PLE_IO",
    "STRATA_QWEN4_EXPERT_CACHE",
    "STRATA_QWEN4_HOST_EXPERT_GIB",
    "STRATA_QWEN4_RESERVE_MIB",
)


def normalize_overrides(
    recipe_row: dict[str, Any],
    overrides: dict[str, Any] | None,
    *,
    inherited: dict[str, str] | None = None,
) -> dict[str, str]:
    """Translate high-level composable runtime knobs into validated VM env vars."""
    if not overrides or not isinstance(overrides, dict):
        return {}
    env = recipe_row.get("env") or {}
    engine = env.get("ENGINE", "exl3")
    native_ctx = int(recipe_row.get("native_ctx") or 262144)
    if engine == "basalt-qwen4":
        limits = {
            "context": ("BASALT_CONTEXT", 4096, native_ctx),
            "disk_cache_mib": ("BASALT_DISK_CACHE_MIB", 0, 1 << 20),
            "max_running": ("BASALT_MAX_RUNNING", 2, 32),
            "spec": ("BASALT_SPEC", 1, 8),
        }
        if overrides.keys() - limits.keys():
            raise ValueError("The Basalt profile supports context, disk_cache_mib, max_running and spec overrides")
        basalt_env = {}
        for key, value in overrides.items():
            name, minimum, maximum = limits[key]
            if isinstance(value, str) and value.isascii() and value.isdecimal():
                value = int(value)
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"Basalt {key} must be an integer between {minimum} and {maximum}")
            default = {"BASALT_MAX_RUNNING": "4", "BASALT_SPEC": "8"}.get(name, "0")
            # An explicit default must still win over a worker environment override.
            if str(value) != env.get(name, default) or name in (inherited or {}):
                basalt_env[name] = str(value)
        return basalt_env
    out: dict[str, str] = {}

    if overrides.get("context") is not None:
        ctx = int(overrides["context"])
        if engine in LLAMA_ENGINES:
            # llama.cpp family: no YaRN stretching here, so the window is capped at the
            # model's native context and may go below the 614K Strata floor.
            out["LLAMA_CONTEXT"] = str(max(4096, min(native_ctx, ctx)))
        elif engine == "vllm":
            out["VLLM_CONTEXT"] = str(max(4096, min(native_ctx, ctx)))
        ctx = max(MIN_CONTEXT_FLOOR, min(MAX_CONTEXT_CEIL, ctx))
        if engine in LLAMA_ENGINES or engine == "vllm":
            pass
        elif engine in ("strata", "strata-orca"):
            out["STRATA_CONTEXT"] = str(ctx)
            if ctx > native_ctx:
                scale_s = f"{round(ctx / float(native_ctx), 6):g}"
                out["STRATA_ROPE_SCALING"] = "yarn"
                out["STRATA_ROPE_SCALE"] = scale_s
                out["STRATA_YARN_ORIG_CTX"] = str(native_ctx)
                if engine == "strata":
                    extra = [
                        "--rope-scaling",
                        "yarn",
                        "--rope-scale",
                        scale_s,
                        "--yarn-orig-ctx",
                        str(native_ctx),
                    ]
                    kv_r = overrides.get("kv_resident")
                    if kv_r is not None and int(kv_r) > 0:
                        extra += ["--kv-resident", str(int(kv_r))]
                    out["STRATA_ENGINE_ARGS"] = " ".join(extra)
        elif engine == "maya":
            out["MAYA_CONTEXT"] = str(min(ctx, native_ctx))
        else:
            out["CACHE_SIZE"] = str(ctx)
            if ctx > native_ctx:
                out["YARN_FACTOR"] = f"{round(ctx / float(native_ctx), 5):g}"

    if overrides.get("kv") is not None:
        kv = str(overrides["kv"]).strip().lower()
        if engine in ("strata", "strata-orca") and kv in ("k8v4", "int8", "q4_0", "fp16"):
            out["STRATA_KV"] = kv
        elif engine == "exl3" and kv in ("4", "6", "8"):
            out["CACHE_QUANT"] = kv
        elif engine == "vllm" and kv in ("auto", "fp8", "fp8_e4m3", "nvfp4"):
            out["VLLM_KV_DTYPE"] = kv
        elif engine in LLAMA_ENGINES and kv in LLAMA_KV_TYPES:
            out["LLAMA_KV"] = kv

    if overrides.get("kv_resident") is not None and engine in ("strata", "strata-orca"):
        kvr = max(0, int(overrides["kv_resident"]))
        out["STRATA_KV_RESIDENT"] = str(kvr) if kvr > 0 else ""

    if overrides.get("drafting") is not None:
        dr = str(overrides["drafting"]).strip().lower()
        if engine == "strata-orca" and dr in ("dflash2", "off"):
            out["STRATA_DRAFTING"] = dr
        elif engine == "exl3" and dr in ("mtp", "off"):
            out["NDT"] = "4" if dr == "mtp" else "0"
        elif engine == "llamacpp" and dr in ("mtp", "off"):
            out["LLAMA_DRAFTING"] = dr
        elif engine == "vllm" and dr in ("mtp", "ngram", "off"):
            out["VLLM_DRAFTING"] = dr
            if dr == "ngram" and overrides.get("spec_tokens") is None:
                out["VLLM_SPEC_CONFIG"] = json.dumps(
                    {"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_min": 2, "prompt_lookup_max": 4}
                )

    if overrides.get("spec_tokens") is not None:
        st_n = max(1, min(8, int(overrides["spec_tokens"])))
        if engine == "vllm":
            dr_eff = str(overrides.get("drafting", "mtp")).lower()
            if dr_eff == "ngram":
                out["VLLM_SPEC_CONFIG"] = json.dumps(
                    {"method": "ngram", "num_speculative_tokens": st_n, "prompt_lookup_min": 2, "prompt_lookup_max": 4}
                )
            else:
                out["VLLM_SPEC_CONFIG"] = json.dumps(
                    {"method": "mtp", "num_speculative_tokens": st_n, "index_share_for_mtp_iteration": True}
                )
        elif engine == "llamacpp":
            out["LLAMA_ENGINE_ARGS"] = f"--spec-draft-n-max {st_n}"
        elif engine == "exl3":
            out["NDT"] = str(st_n)
    if (draft_model := overrides.get("draft_model")) is not None:
        if engine != "vllm" or out.get("VLLM_DRAFTING", env.get("VLLM_DRAFTING")) != "mtp":
            raise ValueError("draft_model requires MTP on vLLM")
        if not isinstance(draft_model, str) or not draft_model.startswith("/") or "\0" in draft_model:
            raise ValueError("draft_model must be an absolute VM path")
        spec = json.loads(out.get("VLLM_SPEC_CONFIG", env.get("VLLM_SPEC_CONFIG")) or "{}")
        if not isinstance(spec, dict) or spec.get("method", "mtp") != "mtp":
            raise ValueError("draft_model requires an MTP speculative configuration")
        spec.pop("subfolder", None)
        spec.update(method="mtp", model=draft_model)
        spec.setdefault("num_speculative_tokens", 1)
        out["VLLM_SPEC_CONFIG"] = json.dumps(spec)
    if overrides.get("max_num_seqs") is not None and engine == "vllm":
        out["VLLM_MAX_NUM_SEQS"] = str(max(1, min(128, int(overrides["max_num_seqs"]))))
    if overrides.get("parallel_slots") is not None and engine == "llamacpp":
        slots = max(1, min(64, int(overrides["parallel_slots"])))
        out["LLAMA_ENGINE_ARGS"] = (out.get("LLAMA_ENGINE_ARGS", env.get("LLAMA_ENGINE_ARGS", "")) +
            f" -np {slots} --kv-unified --kv-unified-per-slot {native_ctx}").strip()
    if overrides.get("gpu_mem_util") is not None and engine == "vllm":
        out["VLLM_GPU_MEM_UTIL"] = f"{max(0.5, min(0.98, float(overrides['gpu_mem_util']))):.2f}"
    if overrides.get("max_batched_tokens") is not None and engine == "vllm":
        out["VLLM_MAX_BATCHED_TOKENS"] = str(max(512, min(65536, int(overrides["max_batched_tokens"]))))
    if (overrides.get("cpu_offload_gb") is not None or overrides.get("kv_offload_gb") is not None or overrides.get("kv_cache_vram_gb") is not None) and engine == "vllm":
        vllm_extra = []
        if overrides.get("cpu_offload_gb") is not None:
            gb = max(0, min(64, int(overrides["cpu_offload_gb"])))
            if gb > 0:
                vllm_extra.append(f"--cpu-offload-gb {gb}")
        if overrides.get("kv_cache_vram_gb") is not None:
            kv_vram = max(0, min(160, int(overrides["kv_cache_vram_gb"])))
            if kv_vram > 0:
                vllm_extra.append(f"--kv-cache-memory-bytes {kv_vram * 1073741824}")
        if overrides.get("kv_offload_gb") is not None:
            kv_gb = max(0, min(256, int(overrides["kv_offload_gb"])))
            if kv_gb > 0:
                vllm_extra.append(f"--kv-offloading-backend native --kv-offloading-size {kv_gb}")
        out["VLLM_EXTRA_ARGS"] = " ".join(vllm_extra)
    if engine == "vllm" and overrides.get("memory_profile") is not None:
        profile = str(overrides["memory_profile"])
        gb = float(overrides.get("cpu_offload_gb", 10))
        if not isfinite(gb):
            raise ValueError("cpu_offload_gb must be finite")
        gb = max(0, min(48, gb))
        args = ["--offload-backend", "uva", "--cpu-offload-gb", f"{gb:g}", "--cpu-offload-params", "experts"] if gb else []
        if profile == "nvfp4":
            out["VLLM_KV_DTYPE"] = "nvfp4"
            args += ["--attention-config", json.dumps({"indexer_kv_dtype": "fp8"})]
        elif profile == "device":
            out["VLLM_KV_DTYPE"] = "fp8_e4m3"
            args += ["--attention-config", json.dumps({"indexer_kv_dtype": "fp8"})]
        elif profile == "hisparse":
            host_pool = float(overrides.get("hisparse_host_gib", 12))
            if not isfinite(host_pool):
                raise ValueError("hisparse_host_gib must be finite")
            host_pool = max(1, min(48, host_pool))
            out["VLLM_KV_DTYPE"] = "fp8_e4m3"
            args += ["--attention-config", json.dumps({"indexer_kv_dtype": "fp8", "hisparse_config": {
                "device_buffer_size": 4224, "eager_host_mirror": True}}),
                "--kv-transfer-config", json.dumps({"kv_connector": "HiSparseConnector", "kv_role": "kv_both",
                    "kv_connector_extra_config": {"host_pool_gib": host_pool}})]
        else:
            raise ValueError("memory_profile must be device, nvfp4 or hisparse")
        out["VLLM_EXTRA_ARGS"] = ""
        out["VLLM_EXTRA_ARGV"] = json.dumps(args)
    if engine == "vllm" and any(overrides.get(key) is not None for key in (
        "max_cudagraph_capture_size", "prefix_match_unit",
    )):
        raw_args = out.get("VLLM_EXTRA_ARGV", env.get("VLLM_EXTRA_ARGV", "[]"))
        try:
            args = json.loads(raw_args) if raw_args else []
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError("VLLM_EXTRA_ARGV must be a JSON list") from exc
        if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
            raise ValueError("VLLM_EXTRA_ARGV must be a JSON list of strings")

        def replace_flag(flag: str, value: str | None) -> None:
            while flag in args:
                index = args.index(flag)
                del args[index]
                if value is not None and index < len(args) and not args[index].startswith("--"):
                    del args[index]
            args[:] = [arg for arg in args if not arg.startswith(f"{flag}=")]
            if value is not None:
                args.extend((flag, value))

        capture_size = overrides.get("max_cudagraph_capture_size")
        if capture_size is not None:
            if type(capture_size) is not int or capture_size <= 0:
                raise ValueError("max_cudagraph_capture_size must be a positive integer")
            replace_flag("--max-cudagraph-capture-size", str(capture_size))

        prefix_match_unit = overrides.get("prefix_match_unit")
        if prefix_match_unit is not None:
            if type(prefix_match_unit) is not int or prefix_match_unit <= 0:
                raise ValueError("prefix_match_unit must be a positive integer")
            replace_flag("--prefix-match-unit", str(prefix_match_unit))
            replace_flag("--enable-mamba-shared-prefix-checkpoint", None)
            replace_flag("--no-enable-mamba-shared-prefix-checkpoint", None)
            args.append("--enable-mamba-shared-prefix-checkpoint")
        out["VLLM_EXTRA_ARGV"] = json.dumps(args)
    if engine == "vllm" and overrides.get("kv_layout") is not None:
        layout = str(overrides["kv_layout"]).strip().upper()
        if layout not in ("AUTO", "BLHNC"):
            raise ValueError("kv_layout must be auto or BLHNC")
        out["VLLM_KV_CACHE_LAYOUT"] = "" if layout == "AUTO" else layout
    llama_keys = ("moe_offload_layers", "kv_offload", "moe_cache_mib", "moe_cache_cpu_share", "load_mode", "threads", "ubatch")
    if any(overrides.get(k) is not None for k in llama_keys) and engine == "llamacpp":
        prev = out.get("LLAMA_ENGINE_ARGS", env.get("LLAMA_ENGINE_ARGS", ""))
        match = re.search(r"--n-cpu-moe\s+(\d+)", prev)
        n_moe = int(match.group(1)) if match else 0
        parts = []
        options = {
            "moe_offload_layers": (r"--n-cpu-moe\s+\d+", "--n-cpu-moe", 0, 64),
            "moe_cache_mib": (r"--moe-cache-mib\s+\d+", "--moe-cache-mib", 0, 262144),
            "threads": (r"-t\s+\d+", "-t", 0, 128),
            "ubatch": (r"-ub\s+\d+", "-ub", 32, 8192),
        }
        for key, (pattern, flag, low, high) in options.items():
            if overrides.get(key) is None:
                continue
            value = max(low, min(high, int(overrides[key])))
            prev = re.sub(pattern, "", prev)
            if key == "moe_offload_layers":
                n_moe = value
            if value > 0:
                parts.append(f"{flag} {value}")
        if overrides.get("kv_offload") is not None:
            prev = re.sub(r"(?:^|\s)-nkvo(?=\s|$)", " ", prev)
            if str(overrides["kv_offload"]).strip().lower() in ("ram", "cpu", "1", "true", "on"):
                parts.append("-nkvo")
        if overrides.get("moe_cache_cpu_share") is not None:
            prev = re.sub(r"--moe-cache-cpu-share\s+[\d.]+", "", prev)
            share = max(0.0, min(0.95, float(overrides["moe_cache_cpu_share"])))
            parts.append(f"--moe-cache-cpu-share {share:.2f}")
        if overrides.get("load_mode") is not None:
            prev = re.sub(r"-lm\s+\w+", "", prev)
            mode = str(overrides["load_mode"]).strip().lower()
            if mode in ("mlock", "dio", "none"):
                parts.append(f"-lm {mode}")
        result = " ".join([prev.strip(), *parts]).strip()
        if n_moe == 0:
            result = re.sub(r"--moe-cache-(?:mib|cpu-share)\s+[\d.]+", "", result)
        out["LLAMA_ENGINE_ARGS"] = " ".join(result.split())
    if overrides.get("max_new_tokens") is not None:
        out["MAX_NEW_TOKENS"] = str(max(256, min(131072, int(overrides["max_new_tokens"]))))
    if overrides.get("vision") is not None:
        vis = str(overrides["vision"]).strip().lower()
        if engine in ("strata", "strata-orca") and vis in ("cpu", "gpu", "none"):
            out["STRATA_VISION"] = vis
        elif engine == "exl3" and vis in ("on", "off", "1", "0"):
            out["VISION"] = "1" if vis in ("on", "1") else "0"
        elif engine == "llamacpp" and vis in ("cpu", "gpu", "none"):
            out["LLAMA_VISION"] = vis
        elif engine == "vllm" and vis in ("on", "off", "1", "0", "gpu", "none"):
            if vis in ("on", "1", "gpu"):
                limits = json.loads(env.get("VLLM_LIMIT_MM") or "{}")
                image = limits.get("image")
                count = image.get("count") if isinstance(image, dict) else image
                if count == 0:
                    image = None
                if (image_limit := overrides.get("image_limit")) is not None:
                    if type(image_limit) is not int or image_limit < 1:
                        raise ValueError("image_limit must be a positive integer")
                    image = {**image, "count": image_limit} if isinstance(image, dict) else image_limit
                out["VLLM_LIMIT_MM"] = json.dumps({"video": 0} if image is None else {"image": image, "video": 0})
                out["VLLM_MM_PROCESSOR_KWARGS"] = env.get("VLLM_MM_PROCESSOR_KWARGS") or json.dumps(
                    {"size": {"longest_edge": 1048576, "shortest_edge": 65536}}
                )
            else:
                out["VLLM_LIMIT_MM"] = json.dumps({"image": 0, "video": 0})
        elif engine == "vllm" and vis == "cpu":
            raise ValueError("This vLLM adapter supports the vision tower on GPU or disabled; CPU vision is available in llama.cpp")
    if engine == "vllm" and overrides.get("ple_storage") is not None:
        storage = str(overrides["ple_storage"])
        if storage not in ("ram", "disk"):
            raise ValueError("ple_storage must be ram or disk")
        out["VLLM_ENGRAM_CONFIG"] = json.dumps({"cpu_offload": storage == "ram", "disk_offload": storage == "disk", "dp_shared_memory": False})
    if engine == "vllm" and overrides.get("indexer_workspace_mb") is not None:
        out["VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"] = str(max(16, min(512, int(overrides["indexer_workspace_mb"]))))
    if engine == "vllm" and overrides.get("expandable_segments"):
        out["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

    if overrides.get("ple_io") is not None and engine == "strata-orca":
        pio = str(overrides["ple_io"]).strip().lower()
        if pio in ("mmap", "direct", "ram"):
            out["STRATA_PLE_IO"] = pio

    if "resident_budget_gib" in overrides and engine == "strata-orca":
        raw_b = overrides.get("resident_budget_gib")
        if raw_b in ("", None, 0, "0"):
            out["STRATA_RESIDENT_BUDGET_GIB"] = ""
        else:
            out["STRATA_RESIDENT_BUDGET_GIB"] = str(max(8, int(raw_b)))

    if overrides.get("engine_source") is not None and engine == "strata-orca":
        src = str(overrides["engine_source"]).strip().lower()
        if src in ("release", "feed", "build"):
            out["STRATA_ENGINE_SOURCE"] = src
    elif overrides.get("engine_source") is not None and engine in LLAMA_ENGINES:
        src = str(overrides["engine_source"]).strip().lower()
        if src in ("auto", "release", "build"):
            out["LLAMA_ENGINE_SOURCE"] = src

    if overrides.get("bf16_tc") is not None and engine == "strata-orca":
        out["STRATA_BF16_TC"] = "1" if str(overrides["bf16_tc"]) in ("1", "true", "True") else "0"

    if overrides.get("runtime_backend") is not None:
        backend = str(overrides["runtime_backend"])
        if backend not in ("llamacpp", "strata-qwen4") or engine != "llamacpp":
            raise ValueError("runtime_backend must be llamacpp or strata-qwen4 for an Orca GGUF model")
        if backend == "strata-qwen4":
            if not recipe_row["id"].endswith("/qwen4-35b-a3b-orca-33g"):
                raise ValueError("Strata trial requires the exact Orca Mix-33G checkpoint")
            if int(overrides.get("parallel_slots", 1)) != 1:
                raise ValueError("Strata shared1M parallel slots are unqualified; the requested slots were not reduced")
            drafting = str(overrides.get("drafting", "mtp"))
            if drafting not in ("mtp", "dflash2"):
                raise ValueError("Strata trial supports MTP or DFlash2")
            out.update(ENGINE="strata-qwen4", STRATA_QWEN4_DRAFTING=drafting,
                       STRATA_QWEN4_SPEC=str(int(overrides.get("spec_tokens", 2))),
                       STRATA_QWEN4_PARALLEL_SLOTS="1")
    return out


def load(path: str | Path | None = None) -> dict[str, Any]:
    target = resolve_recipes_path(path)
    with target.open(encoding="utf-8") as fh:
        reg = json.load(fh)
    problems = validate(reg)
    if problems:
        raise ValueError(f"{target.name}: {'; '.join(problems)}")
    return reg


def _validate_llama(mid: str, m: dict[str, Any]) -> list[str]:
    """Validate a llama.cpp-family model (mainline `llamacpp` or `ik-llama`)."""
    out: list[str] = []
    ll = m.get("llama") or {}
    want_flavor = "mainline" if m.get("engine") == "llamacpp" else "ik"
    if ll.get("flavor") != want_flavor:
        out.append(f"model {mid}: llama.flavor must be {want_flavor} for engine {m.get('engine')}")
    if not re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+", str(ll.get("repo", ""))):
        out.append(f"model {mid}: llama.repo missing or malformed")
    if not re.fullmatch(r"[0-9a-f]{40}", str(ll.get("commit", ""))):
        out.append(f"model {mid}: llama.commit must be a pinned 40-character commit")
    if not re.fullmatch(r"/[^\s]+", str(ll.get("dir", ""))):
        out.append(f"model {mid}: llama.dir missing or malformed")
    rel = ll.get("release") or {}
    for key, pat in (("repo", r"[\w.-]+/[\w.-]+"), ("tag", r"[\w.+-]+"), ("target", r"[\w.-]+")):
        if not re.fullmatch(pat, str(rel.get(key, ""))):
            out.append(f"model {mid}: llama.release.{key} missing or malformed")
    if not re.fullmatch(r"[\w.\-]+\.gguf", str(ll.get("model_file", ""))):
        out.append(f"model {mid}: llama.model_file must be a bare .gguf file name")
    include = ll.get("include")
    if not isinstance(include, list) or not include or not all(
        isinstance(i, str) and re.fullmatch(r"[\w.\-*?\[\]/]+", i) for i in include
    ):
        out.append(f"model {mid}: llama.include must be a non-empty list of file globs")
    if ll.get("flatten") is not None and not re.fullmatch(r"[\w.\-]+", str(ll["flatten"])):
        out.append(f"model {mid}: llama.flatten must be a bare directory name")
    for key in ("min_disk_gib", "min_vram_gib"):
        v = ll.get(key)
        if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
            out.append(f"model {mid}: llama.{key} must be a positive integer")
    native_ctx = m.get("native_ctx")
    if isinstance(native_ctx, bool) or not isinstance(native_ctx, int) or native_ctx <= 0:
        out.append(f"model {mid}: native_ctx must be a positive integer")
        native_ctx = 0
    ctx = ll.get("context")
    if isinstance(ctx, bool) or not isinstance(ctx, int) or ctx < 4096 or (native_ctx and ctx > native_ctx):
        out.append(f"model {mid}: llama.context must be an integer from 4096 through native_ctx")
    if ll.get("kv") not in LLAMA_KV_TYPES:
        out.append(f"model {mid}: llama.kv must be one of {'/'.join(LLAMA_KV_TYPES)}")
    if ll.get("drafting", "off") not in ("mtp", "off"):
        out.append(f"model {mid}: llama.drafting must be mtp or off")
    if ll.get("drafting") == "mtp" and m.get("engine") != "llamacpp":
        out.append(f"model {mid}: MTP drafting is only wired for the mainline llamacpp engine")
    args = ll.get("args")
    if not isinstance(args, list) or not all(isinstance(a, str) and LLAMA_ARG_TOKEN.fullmatch(a) for a in args):
        out.append(f"model {mid}: llama.args must be a list of plain argument tokens")
    if m.get("vision"):
        mm = ll.get("mmproj") or {}
        if m.get("engine") != "llamacpp":
            out.append(f"model {mid}: vision mmproj is only wired for the mainline llamacpp engine")
        elif (
            not re.fullmatch(r"[\w.-]+/[\w.-]+", str(mm.get("repo", "")))
            or not re.fullmatch(r"[0-9a-f]{40}", str(mm.get("revision", "")))
            or not re.fullmatch(r"[\w.\-]+\.gguf", str(mm.get("file", "")))
        ):
            out.append(f"model {mid}: vision=true requires llama.mmproj with repo, 40-char revision, and .gguf file")
    if not re.fullmatch(r"[0-9a-f]{40}", str(m.get("revision", ""))):
        out.append(f"model {mid}: llama.cpp model revision must be a pinned 40-character commit")
    return out


def _validate_vllm(mid: str, m: dict[str, Any]) -> list[str]:
    """Validate a vLLM model entry."""
    out: list[str] = []
    vl = m.get("vllm") or {}
    if not re.fullmatch(r"[0-9a-f]{40}", str(m.get("revision", ""))):
        out.append(f"model {mid}: vLLM model revision must be a pinned 40-character commit")
    native_ctx = m.get("native_ctx")
    if isinstance(native_ctx, bool) or not isinstance(native_ctx, int) or native_ctx <= 0:
        out.append(f"model {mid}: native_ctx must be a positive integer")
        native_ctx = 0
    ctx = vl.get("context")
    if isinstance(ctx, bool) or not isinstance(ctx, int) or ctx < 4096 or (native_ctx and ctx > native_ctx):
        out.append(f"model {mid}: vllm.context must be an integer from 4096 through native_ctx")
    for key in ("max_num_seqs", "max_batched_tokens", "min_disk_gib", "min_vram_gib"):
        v = vl.get(key)
        if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
            out.append(f"model {mid}: vllm.{key} must be a positive integer")
    if vl.get("drafting", "off") not in ("mtp", "ngram", "off"):
        out.append(f"model {mid}: vllm.drafting must be mtp, ngram, or off")
    return out


def validate(reg: dict[str, Any]) -> list[str]:
    """Validate every GPU, model, and recipe contract before anything can bill."""
    out: list[str] = []
    gpus = {g.get("id"): g for g in reg.get("gpus") or []}
    models = {m.get("id"): m for m in reg.get("models") or []}

    for g in gpus.values():
        for k in ("card", "accelerator", "shape", "vram_gb", "min_vram_gib"):
            if g.get(k) in (None, ""):
                out.append(f"gpu {g.get('id')}: no {k}")
        rate = g.get("cu_per_hour")
        if "cu_per_hour" not in g or (rate is not None and (not isinstance(rate, (int, float)) or rate <= 0)):
            out.append(f"gpu {g.get('id')}: cu_per_hour must be positive or null when unknown")
        if g.get("shape") not in ("hm", "st"):
            out.append(f"gpu {g.get('id')}: shape must be hm or st")

    dirs: dict[str | None, str | None] = {}
    for m in models.values():
        mid = m.get("id")
        for k in ("name", "repo", "revision", "dir", "served_id"):
            if not m.get(k):
                out.append(f"model {mid}: no {k}")
        if len(m.get("short") or "") > 24:
            out.append(f"model {mid}: short is over 24 characters")
        if m.get("engine", "exl3") not in ENGINES:
            out.append(f"model {mid}: engine must be one of {'/'.join(ENGINES)}")
        if m.get("gate", "none") not in GATES:
            out.append(f"model {mid}: gate must be one of {'/'.join(GATES)}")

        if m.get("engine") == "strata-orca":
            o = m.get("orca") or {}
            if not re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+", str(o.get("repo", ""))):
                out.append(f"model {mid}: orca.repo missing or malformed")
            if not re.fullmatch(r"[0-9a-f]{40}", str(o.get("commit", ""))):
                out.append(f"model {mid}: orca.commit must be a pinned 40-character commit")
            if not re.fullmatch(r"[A-Z0-9_]+", str(o.get("quant", ""))):
                out.append(f"model {mid}: orca.quant missing or malformed")
            if o.get("vision_file") is not None and not re.fullmatch(
                r"[\w.\-]+\.gguf", str(o["vision_file"])
            ):
                out.append(f"model {mid}: orca.vision_file must be a bare .gguf file name")
            if not re.fullmatch(r"/[^\s]+", str(o.get("dir", ""))):
                out.append(f"model {mid}: orca.dir missing or malformed")
            arena = o.get("arena_gib")
            if isinstance(arena, bool) or not isinstance(arena, (int, float)) or arena <= 0:
                out.append(f"model {mid}: orca.arena_gib must be a positive number")
            drafter = o.get("drafter", "dflash2")
            if drafter not in ORCA_DRAFTINGS:
                out.append(
                    f"model {mid}: orca.drafter must be one of {'/'.join(ORCA_DRAFTINGS)} "
                    "(the Orca pack carries no MTP layer)"
                )
            if m.get("gate") != "hf":
                out.append(f"model {mid}: the Orca GGUF repository is gated: gate must be hf")
            if not re.fullmatch(r"[0-9a-f]{40}", str(m.get("revision", ""))):
                out.append(f"model {mid}: Orca model revision must be a pinned 40-character commit")
            if o.get("drafter") == "dflash2":
                d = o.get("dflash2") or {}
                if not re.fullmatch(r"[\w.-]+/[\w.-]+", str(d.get("repo", ""))):
                    out.append(f"model {mid}: orca.dflash2.repo missing or malformed")
                if not re.fullmatch(r"[0-9a-f]{40}", str(d.get("revision", ""))):
                    out.append(f"model {mid}: orca.dflash2.revision must be a pinned 40-character commit")
                for key in ("size", "sha256"):
                    if not str(d.get(key, "")):
                        out.append(f"model {mid}: orca.dflash2.{key} missing")
                if not re.fullmatch(r"[0-9a-f]{64}", str(d.get("sha256", ""))):
                    out.append(f"model {mid}: orca.dflash2.sha256 must be 64 hex characters")

        if m.get("engine") == "strata":
            s = m.get("strata") or {}
            if "build" in s and not isinstance(s["build"], bool):
                out.append(f"model {mid}: strata.build must be boolean")
            source_build = s.get("build", False) is True
            cuda_pattern = r"^(?:auto|1[23])$" if source_build else r"1[23]$"
            required = [
                ("repo", r"https://github\.com/[\w.-]+/[\w.-]+$"),
                ("commit", r"[0-9a-f]{40}$"),
                ("cuda", cuda_pattern),
                ("quant", r"[A-Z0-9_]+$"),
            ]
            if source_build:
                if s.get("release") or s.get("sha256"):
                    out.append(f"model {mid}: source-built strata must not specify release or sha256")
            else:
                required += [("release", r"https://\S+/$"), ("sha256", r"[0-9a-f]{64}$")]
            for k, pat in required:
                if not re.match(pat, str(s.get(k, ""))):
                    out.append(f"model {mid}: strata.{k} missing or malformed")

        if m.get("engine") == "maya":
            maya = m.get("maya") or {}
            required_maya = {
                "repo": r"https://github\.com/[\w.-]+/[\w.-]+\.git$",
                "commit": r"[0-9a-f]{40}$",
                "model": r"Maya-(?:S|M|L)$",
                "data_dir": r"/[^\s]+$",
                "model_dir": r"/[^\s]+$",
            }
            for key, pattern in required_maya.items():
                if not re.fullmatch(pattern, str(maya.get(key, ""))):
                    out.append(f"model {mid}: maya.{key} missing or malformed")
            if maya.get("model_dir") != m.get("dir"):
                out.append(f"model {mid}: maya.model_dir must match dir")
            if not re.fullmatch(r"[0-9a-f]{40}", str(m.get("revision", ""))):
                out.append(f"model {mid}: Maya model revision must be a pinned 40-character commit")
            native_ctx = m.get("native_ctx")
            if isinstance(native_ctx, bool) or not isinstance(native_ctx, int) or native_ctx <= 0:
                out.append(f"model {mid}: native_ctx must be a positive integer")
            context = maya.get("context")
            if (
                isinstance(context, bool)
                or not isinstance(context, int)
                or context < 4096
                or isinstance(native_ctx, bool)
                or not isinstance(native_ctx, int)
                or native_ctx <= 0
                or context > native_ctx
            ):
                out.append(f"model {mid}: maya.context must be an integer from 4096 through native_ctx")
            reserve_mb = maya.get("reserve_mb")
            if isinstance(reserve_mb, bool) or not isinstance(reserve_mb, int) or reserve_mb <= 0:
                out.append(f"model {mid}: maya.reserve_mb must be a positive integer")
            for key in ("min_disk_gib", "min_vram_gib"):
                if not isinstance(maya.get(key), int) or maya[key] <= 0:
                    out.append(f"model {mid}: maya.{key} must be a positive integer")
            if not isinstance(maya.get("gpu"), int) or maya["gpu"] < 0:
                out.append(f"model {mid}: maya.gpu must be a non-negative integer index")
            if (
                not isinstance(maya.get("vision"), bool)
                or maya.get("vision") is not False
                or m.get("vision") is not False
            ):
                out.append(f"model {mid}: Maya currently requires text-only vision=false")

        if m.get("engine") in LLAMA_ENGINES:
            out.extend(_validate_llama(mid, m))
        elif m.get("engine") == "vllm":
            out.extend(_validate_vllm(mid, m))

        if m.get("dir") in dirs:
            out.append(f"models {dirs[m['dir']]} and {mid} share {m['dir']}")
        if m.get("engine") == "strata-orca":
            odir = (m.get("orca") or {}).get("dir")
            if odir in dirs:
                out.append(f"models {dirs[odir]} and {mid} share the Strata checkout {odir}")
            dirs.setdefault(odir, mid)
        dirs.setdefault(m.get("dir"), mid)

    seen: set[str] = set()
    for r in reg.get("recipes") or []:
        rid = r.get("id")
        if not rid or rid in seen:
            out.append(f"recipe id missing or repeated: {rid!r}")
        if rid:
            seen.add(rid)
        if r.get("gpu") not in gpus:
            out.append(f"{rid}: unknown gpu {r.get('gpu')!r}")
        if r.get("model") not in models:
            out.append(f"{rid}: unknown model {r.get('model')!r}")
        elif models[r["model"]].get("engine") == "basalt-qwen4" and r.get("gpu") != "l4":
            out.append(f"{rid}: the pinned Basalt SM89 profile targets the L4")
        if r.get("status") not in STATUSES:
            out.append(f"{rid}: status must be one of {'/'.join(STATUSES)}")
        for k, v in (r.get("env") or {}).items():
            if not ENV_NAME.match(k) or isinstance(v, bool) or not isinstance(v, (int, float, str)):
                out.append(f"{rid}: env {k} must be an UPPER_CASE name with a scalar value")
        for k, f in (r.get("facts") or {}).items():
            if not isinstance(f, dict) or "measured" not in f:
                out.append(f"{rid}: fact {k} needs {{v, measured, src}}")
    if not reg.get("recipes"):
        out.append("no recipes")
    default = reg.get("default_recipe")
    if default is not None and not any(
        row.get("id") == default and row.get("status") in ("verified", "unmeasured")
        for row in reg.get("recipes") or []
    ):
        out.append("default_recipe must name a runnable catalog profile")
    return out


def index(reg: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    return (
        {g["id"]: g for g in reg["gpus"]},
        {m["id"]: m for m in reg["models"]},
        {r["id"]: r for r in reg["recipes"]},
    )


def find(reg: dict[str, Any], rid: str) -> dict[str, Any]:
    recipes = index(reg)[2]
    if rid not in recipes:
        raise KeyError(f"no recipe {rid!r} (have: {', '.join(sorted(recipes))})")
    return recipes[rid]


def _scalar(v: Any) -> str:
    if isinstance(v, float) and v.is_integer():
        return str(int(v)) if abs(v) >= 1 else str(v)
    return str(v)


def launch_env(reg: dict[str, Any], rid: str) -> dict[str, str]:
    """Build the full VM environment dict for a recipe."""
    gpus, models, _ = index(reg)
    r = find(reg, rid)
    g, m = gpus[r["gpu"]], models[r["model"]]
    env: dict[str, Any] = {
        "RECIPE": r["id"],
        "ACCELERATOR": g["accelerator"],
        "SHAPE": g["shape"],
        "MIN_VRAM_GIB": g["min_vram_gib"],
        "MODEL_REPO": m["repo"],
        "MODEL_REVISION": m["revision"],
        "MODEL_DIR": m["dir"],
        "MODEL_ID": m["served_id"],
        "MODEL_GATE": m.get("gate", "none"),
        "MTP": 1 if m.get("mtp") else 0,
        "NGRAM": 1 if m.get("ngram") else 0,
        "ENGINE": m.get("engine", "exl3"),
    }
    if m.get("engine") == "strata-orca":
        o = m["orca"]
        env.update(
            {
                "STRATA_REPO": o["repo"],
                "STRATA_COMMIT": o["commit"],
                "STRATA_DIR": o["dir"],
                "STRATA_CUDA": o.get("cuda", "auto"),
                "STRATA_BUILD": "1",
                "STRATA_ENGINE_SOURCE": o.get("engine_source", "release"),
                "ORCA_REPO": m["repo"],
                "ORCA_REVISION": m["revision"],
                "ORCA_QUANT": o["quant"],
                "ORCA_DIR": m["dir"],
                "ORCA_ARENA_GIB": o["arena_gib"],
                "STRATA_DRAFTING": o.get("drafter", "dflash2"),
                "STRATA_VISION": "cpu" if m.get("vision") else "none",
                "ORCA_MMPROJ_FILE": o.get("vision_file", "") if m.get("vision") else "",
            }
        )
        d = o.get("dflash2") or {}
        if o.get("drafter", "dflash2") == "dflash2":
            env.update(
                {
                    "ORCA_DF2_REPO": d["repo"],
                    "ORCA_DF2_REVISION": d["revision"],
                    "ORCA_DF2_SIZE": d["size"],
                    "ORCA_DF2_SHA256": d["sha256"],
                }
            )
    elif m.get("engine") == "strata":
        s = m["strata"]
        env.update(
            {
                "STRATA_REPO": s["repo"],
                "STRATA_COMMIT": s["commit"],
                "STRATA_PREBUILT_URL": s.get("release", ""),
                "STRATA_SHA256": s.get("sha256", ""),
                "STRATA_CUDA": s["cuda"],
                "STRATA_MODEL": s["quant"],
                "STRATA_BUILD": "1" if s.get("build", False) else "0",
                "STRATA_DIR": s.get("dir", "/content/strata"),
                "STRATA_VISION": "gpu" if m.get("vision") else "none",
            }
        )
    elif m.get("engine") == "maya":
        maya = m["maya"]
        env.update(
            {
                "MAYA_REPO": maya["repo"],
                "MAYA_COMMIT": maya["commit"],
                "MAYA_MODEL": maya["model"],
                "MAYA_MODEL_REPO": m["repo"],
                "MAYA_MODEL_REVISION": m["revision"],
                "MAYA_CONTEXT": maya["context"],
                "MAYA_GPU": maya["gpu"],
                "MAYA_DATA_DIR": maya["data_dir"],
                "MAYA_MODEL_DIR": maya["model_dir"],
                "MAYA_MIN_DISK_GIB": maya["min_disk_gib"],
                "MAYA_MIN_VRAM_GIB": maya["min_vram_gib"],
                "MAYA_RESERVE_MB": maya["reserve_mb"],
                "MAYA_VISION": 1 if maya["vision"] else 0,
            }
        )
    elif m.get("engine") in LLAMA_ENGINES:
        ll = m["llama"]
        rel = ll["release"]
        env.update(
            {
                "LLAMA_FLAVOR": ll["flavor"],
                "LLAMA_REPO": ll["repo"],
                "LLAMA_COMMIT": ll["commit"],
                "LLAMA_DIR": ll["dir"],
                "LLAMA_RELEASE_REPO": rel["repo"],
                "LLAMA_RELEASE_TAG": rel["tag"],
                "LLAMA_RELEASE_TARGET": rel["target"],
                "LLAMA_ENGINE_SOURCE": ll.get("engine_source", "release"),
                "LLAMA_MODEL_FILE": ll["model_file"],
                "LLAMA_INCLUDE": ";".join(ll["include"]),
                "LLAMA_FLATTEN": ll.get("flatten", ""),
                "LLAMA_MIN_DISK_GIB": ll["min_disk_gib"],
                "LLAMA_MIN_VRAM_GIB": ll["min_vram_gib"],
                "LLAMA_CONTEXT": ll["context"],
                "LLAMA_KV": ll["kv"],
                "LLAMA_DRAFTING": ll.get("drafting", "off"),
                "LLAMA_VISION": "cpu" if m.get("vision") else "none",
                "LLAMA_MMPROJ_REPO": (ll.get("mmproj") or {}).get("repo", ""),
                "LLAMA_MMPROJ_REVISION": (ll.get("mmproj") or {}).get("revision", ""),
                "LLAMA_MMPROJ_FILE": (ll.get("mmproj") or {}).get("file", ""),
                "LLAMA_ARGS": " ".join(ll["args"]),
            }
        )
    elif m.get("engine") == "vllm":
        vl = m["vllm"]
        env.update(
            {
                "VLLM_CONTEXT": vl["context"],
                "VLLM_MAX_NUM_SEQS": vl["max_num_seqs"],
                "VLLM_MAX_BATCHED_TOKENS": vl["max_batched_tokens"],
                "VLLM_GPU_MEM_UTIL": vl.get("gpu_mem_util", 0.92),
                "VLLM_KV_DTYPE": vl.get("kv_dtype", "auto"),
                "VLLM_DRAFTING": vl.get("drafting", "mtp"),
                "VLLM_MIN_DISK_GIB": vl["min_disk_gib"],
                "VLLM_MIN_VRAM_GIB": vl["min_vram_gib"],
                "VLLM_NIGHTLY": 1 if vl.get("nightly", True) else 0,
                "VLLM_ENGRAM_CONFIG": vl.get("engram_config", ""),
                "VLLM_LIMIT_MM": vl.get("limit_mm", ""),
                "VLLM_TOOL_PARSER": vl.get("tool_parser", ""),
                "VLLM_REASONING_PARSER": vl.get("reasoning_parser", ""),
                "VLLM_SPEC_CONFIG": vl.get("spec_config", ""),
            }
        )
    env.update(r.get("env") or {})
    return {k: _scalar(v) for k, v in env.items()}


def facts(reg: dict[str, Any], rid: str) -> dict[str, Any]:
    """Merge GPU-level facts with recipe-level facts."""
    gpus, _, _ = index(reg)
    r = find(reg, rid)
    out = dict(gpus[r["gpu"]].get("facts") or {})
    out.update(r.get("facts") or {})
    return out


def flat(reg: dict[str, Any]) -> list[dict[str, Any]]:
    """Denormalized recipe list for the Control Plane UI and CLI."""
    gpus, models, _ = index(reg)
    out: list[dict[str, Any]] = []
    for r in reg["recipes"]:
        g, m = gpus[r["gpu"]], models[r["model"]]
        out.append(
            {
                "id": r["id"],
                "status": r["status"],
                "verified": r["status"] == "verified",
                "runnable": r["status"] != "placeholder",
                "gpu": g["id"],
                "card": g["card"],
                "accelerator": g["accelerator"],
                "shape": g["shape"],
                "cu_per_hour": g["cu_per_hour"],
                "vram_gb": g["vram_gb"],
                "ram_gb": g.get("ram_gb"),
                "model_id": m["id"],
                "model": m["name"],
                "params": m.get("params"),
                "engine": m.get("engine", "exl3"),
                "native_ctx": m.get("native_ctx"),
                "vision": bool(m.get("vision")),
                "bytes": m.get("bytes"),
                "arena_gib": (m.get("orca") or {}).get("arena_gib"),
                "quant": m.get("quant"),
                "short": m.get("short") or (m.get("quant") or "").split(",")[0],
                "served_id": m["served_id"],
                "gate": m.get("gate", "none"),
                "eta_min": r.get("eta_min"),
                "env": launch_env(reg, r["id"]),
                "facts": facts(reg, r["id"]),
                "why": r.get("why") or {},
            }
        )
    return out


def catalog_views(reg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (recipes, gpus, models) formatted for /control/status."""
    recipes = flat(reg)
    gpus = [
        {
            k: g.get(k)
            for k in ("id", "card", "accelerator", "shape", "vram_gb", "ram_gb", "cu_per_hour", "facts")
        }
        for g in reg["gpus"]
    ]
    models = [
        {
            k: m.get(k)
            for k in (
                "id",
                "name",
                "short",
                "params",
                "quant",
                "engine",
                "gate",
                "served_id",
                "native_ctx",
                "vision",
                "bytes",
                "mtp",
                "ngram",
                "wizard_profile",
            )
        }
        for m in reg["models"]
    ]
    return recipes, gpus, models


def render_sh_env(env: dict[str, str]) -> str:
    """Render shell lines that respect caller-provided env overrides."""
    return "\n".join(
        f'[ -n "${{{k}+x}}" ] || {k}={shlex.quote(v)}; export {k}' for k, v in env.items()
    )


def render_vmenv(
    reg: dict[str, Any],
    rid: str,
    environ: dict[str, str] | None = None,
) -> str:
    """Render the /content/collabosm_env.sh exports sourced on the VM."""
    env = launch_env(reg, rid)
    src = os.environ if environ is None else environ
    keys = list(env) + [k for k in VM_EXTRA if k not in env]
    lines: list[str] = []
    for k in keys:
        v = src.get(k, env.get(k))
        if v is not None:
            lines.append(f"export {k}={shlex.quote(str(v))}")
    return "\n".join(lines) + "\n"
