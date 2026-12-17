"""Tests for recipes.json schema, 614K-1M context floor, overrides, and Maya pins."""

from __future__ import annotations

import copy
import json

import pytest
from typer.testing import CliRunner

from collabosm import recipes
from collabosm.cli import app

MAYA_RECIPE_ID = "a100-80g-hm/glm53-flash-maya-l"


def test_bundled_registry_is_valid_and_meets_614k_floor() -> None:
    reg = recipes.load()
    assert recipes.validate(reg) == []
    rows = recipes.flat(reg)
    assert {row["id"] for row in rows} == {row["id"] for row in reg["recipes"]}
    assert {"T4", "L4", "G4", "H100", "A100"} <= {row["accelerator"] for row in rows}
    for row in rows:
        if row["engine"] in recipes.LLAMA_ENGINES or row["engine"] == "vllm":
            continue  # llama.cpp and vLLM run at native/configured window, no YaRN floor
        ctx_fact = (row["facts"].get("context") or {}).get("v")
        assert isinstance(ctx_fact, int)
        assert ctx_fact >= recipes.MIN_CONTEXT_FLOOR, f"{row['id']} context {ctx_fact} < 614224"


def test_orca_a100_80g_defaults_to_1m_context() -> None:
    reg = recipes.load()
    env = recipes.launch_env(reg, "a100-80g-hm/qwen38-fn-orca")
    assert env["STRATA_CONTEXT"] == "1048576"
    assert env["STRATA_KV"] == "k8v4"
    assert env["STRATA_ROPE_SCALING"] == "yarn"
    assert env["STRATA_ROPE_SCALE"] == "4"
    assert env["STRATA_YARN_ORIG_CTX"] == "262144"


def test_l4_default_uses_a_shared_dynamic_vllm_pool() -> None:
    reg = recipes.load()
    env = recipes.launch_env(reg, reg["default_recipe"])
    assert env["ACCELERATOR"] == "L4"
    assert env["VLLM_CONTEXT"] == "1048576"
    assert env["VLLM_KV_DTYPE"] == "nvfp4"
    assert env["VLLM_DRAFTING"] == "mtp"
    assert env["VLLM_MAX_NUM_SEQS"] == "32"
    assert env["VLLM_LONG_PREFILL_THRESHOLD"] == "256"
    engram = json.loads(env["VLLM_ENGRAM_CONFIG"])
    assert engram["cpu_offload"] is True
    assert engram["disk_offload"] is False


def test_qwen4_vllm_cache_layout_is_explicit_and_reversible() -> None:
    reg = recipes.load()
    row = next(row for row in recipes.flat(reg) if row["id"] == reg["default_recipe"])
    assert "VLLM_KV_CACHE_LAYOUT" not in row["env"]
    assert recipes.normalize_overrides(row, {"kv_layout": "BLHNC"}) == {"VLLM_KV_CACHE_LAYOUT": "BLHNC"}
    assert recipes.normalize_overrides(row, {"kv_layout": "auto"}) == {"VLLM_KV_CACHE_LAYOUT": ""}


def test_basalt_context_override_preserves_the_qualified_launch_profile() -> None:
    reg = recipes.load()
    row = next(row for row in recipes.flat(reg) if row["id"] == "l4/qwen4-35b-a3b-orca-33g-basalt")
    assert recipes.normalize_overrides(row, {"context": 820000}) == {}
    assert recipes.normalize_overrides(row, {"context": "820000"}) == {}
    assert recipes.normalize_overrides(row, {"context": 1048576}) == {"BASALT_CONTEXT": "1048576"}
    for invalid in (4095, 1048577, 820000.5, True):
        with pytest.raises(ValueError, match="Basalt context must be an integer"):
            recipes.normalize_overrides(row, {"context": invalid})
    with pytest.raises(ValueError, match="supports context, disk_cache_mib, max_running and spec"):
        recipes.normalize_overrides(row, {"context": 1048576, "kv": "fp16"})
    assert recipes.normalize_overrides(row, {"disk_cache_mib": 0, "max_running": 4, "spec": 8}) == {}
    knobs = recipes.normalize_overrides(row, {"max_running": 8, "spec": 4})
    assert knobs == {"BASALT_MAX_RUNNING": "8", "BASALT_SPEC": "4"}
    rendered = recipes.render_vmenv(reg, row["id"], knobs)
    assert "export BASALT_MAX_RUNNING=8" in rendered and "export BASALT_SPEC=4" in rendered
    for k, v in (("max_running", 1), ("max_running", 33), ("spec", True), ("spec", 9)):
        with pytest.raises(ValueError):
            recipes.normalize_overrides(row, {k: v})
    overrides = recipes.normalize_overrides(row, {"context": 1048576, "disk_cache_mib": 20480})
    assert overrides == {
        "BASALT_CONTEXT": "1048576", "BASALT_DISK_CACHE_MIB": "20480",
    }
    vm_env = recipes.render_vmenv(reg, row["id"], overrides)
    assert "export BASALT_DISK_CACHE_MIB=20480\n" in vm_env
    with pytest.raises(ValueError, match="Basalt disk_cache_mib must be an integer"):
        recipes.normalize_overrides(row, {"disk_cache_mib": -1})


def test_hisparse_preserves_fractional_memory_budgets() -> None:
    reg = recipes.load()
    row = next(row for row in recipes.flat(reg) if row["id"] == "l4/qwen4-35b-a3b-orca-w4a16-vllm")
    overrides = recipes.normalize_overrides(row, {
        "memory_profile": "hisparse", "cpu_offload_gb": 2.5, "hisparse_host_gib": 10.25,
    })
    argv = json.loads(overrides["VLLM_EXTRA_ARGV"])
    assert argv[argv.index("--cpu-offload-gb") + 1] == "2.5"
    transfer = json.loads(argv[argv.index("--kv-transfer-config") + 1])
    assert transfer["kv_connector_extra_config"]["host_pool_gib"] == 10.25


def test_vllm_cudagraph_capture_override_preserves_slots_and_extra_argv() -> None:
    reg = recipes.load()
    row = next(row for row in recipes.flat(reg) if row["id"] == "l4/qwen4-35b-a3b-orca-w4a16-vllm")
    flag = "--max-cudagraph-capture-size"

    # Without this opt-in, the recipe and its existing launch args stay untouched.
    assert recipes.normalize_overrides(row, None) == {}
    base_argv = json.loads(row["env"].get("VLLM_EXTRA_ARGV", "[]"))
    max_only = recipes.normalize_overrides(row, {"max_cudagraph_capture_size": 32})
    max_only_argv = json.loads(max_only["VLLM_EXTRA_ARGV"])
    assert max_only_argv[:-2] == base_argv
    assert max_only_argv[-2:] == [flag, "32"]
    for invalid in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="max_cudagraph_capture_size must be a positive integer"):
            recipes.normalize_overrides(row, {"max_cudagraph_capture_size": invalid})

    # The generic capture override can also be reapplied over the HiSparse profile.
    overrides = recipes.normalize_overrides(row, {
        "memory_profile": "hisparse",
        "max_num_seqs": 32,
        "drafting": "mtp",
        "spec_tokens": 1,
        "vision": "gpu",
        "max_cudagraph_capture_size": 32,
    })
    argv = json.loads(overrides["VLLM_EXTRA_ARGV"])
    assert argv.count(flag) == 1
    assert argv[argv.index(flag) + 1] == "32"
    assert "--kv-transfer-config" in argv
    assert overrides["VLLM_MAX_NUM_SEQS"] == "32"
    assert overrides["VLLM_DRAFTING"] == "mtp"
    assert json.loads(overrides["VLLM_SPEC_CONFIG"])["num_speculative_tokens"] == 1
    assert json.loads(overrides["VLLM_LIMIT_MM"]) == {"video": 0}


def test_vllm_prefix_match_unit_composes_with_nvfp4_hisparse_and_capture() -> None:
    reg = recipes.load()
    row = next(row for row in recipes.flat(reg) if row["id"] == "l4/qwen4-35b-a3b-orca-w4a16-vllm")
    row["env"]["VLLM_EXTRA_ARGV"] = json.dumps([
        "--prefix-match-unit", "8",
        "--enable-mamba-shared-prefix-checkpoint",
        "--no-enable-mamba-shared-prefix-checkpoint", "-O2",
        "--max-cudagraph-capture-size", "4",
        "--keep-existing", "yes",
    ])

    common = {"prefix_match_unit": 16, "max_cudagraph_capture_size": 32, "max_num_seqs": 32}
    standalone = recipes.normalize_overrides(row, common)
    standalone_argv = json.loads(standalone["VLLM_EXTRA_ARGV"])
    assert standalone_argv.count("--prefix-match-unit") == 1
    assert standalone_argv.count("--enable-mamba-shared-prefix-checkpoint") == 1
    assert "--no-enable-mamba-shared-prefix-checkpoint" not in standalone_argv
    assert "-O2" in standalone_argv
    assert standalone_argv.count("--max-cudagraph-capture-size") == 1
    assert standalone_argv[standalone_argv.index("--keep-existing") + 1] == "yes"

    # A selected memory profile contributes its own KV and offload settings.
    row["env"].pop("VLLM_EXTRA_ARGV")
    for profile in ("nvfp4", "hisparse"):
        overrides = recipes.normalize_overrides(row, {
            **common,
            "memory_profile": profile,
            "cpu_offload_gb": 2.5,
            "hisparse_host_gib": 10.25,
        })
        argv = json.loads(overrides["VLLM_EXTRA_ARGV"])

        assert argv.count("--prefix-match-unit") == 1
        assert argv[argv.index("--prefix-match-unit") + 1] == "16"
        assert argv.count("--enable-mamba-shared-prefix-checkpoint") == 1
        assert "--no-enable-mamba-shared-prefix-checkpoint" not in argv
        assert argv.count("--max-cudagraph-capture-size") == 1
        assert argv[argv.index("--max-cudagraph-capture-size") + 1] == "32"
        assert overrides["VLLM_MAX_NUM_SEQS"] == "32"
        if profile == "nvfp4":
            assert overrides["VLLM_KV_DTYPE"] == "nvfp4"
            attention = json.loads(argv[argv.index("--attention-config") + 1])
            assert attention["indexer_kv_dtype"] == "fp8"
        else:
            assert overrides["VLLM_KV_DTYPE"] == "fp8_e4m3"
            transfer = json.loads(argv[argv.index("--kv-transfer-config") + 1])
            assert transfer["kv_connector"] == "HiSparseConnector"
            assert transfer["kv_connector_extra_config"]["host_pool_gib"] == 10.25


def test_vllm_prefix_match_unit_requires_positive_integer() -> None:
    reg = recipes.load()
    row = next(row for row in recipes.flat(reg) if row["id"] == "l4/qwen4-35b-a3b-orca-w4a16-vllm")
    for invalid in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="prefix_match_unit must be a positive integer"):
            recipes.normalize_overrides(row, {"prefix_match_unit": invalid})


def test_vllm_draft_model_preserves_mtp_options() -> None:
    row = next(r for r in recipes.flat(recipes.load()) if r["id"] == "l4/qwen4-35b-a3b-orca-w4a16-vllm")
    draft_model = "/content/models/example-mtp"

    for options, expected_depth in (({}, 1), ({"drafting": "mtp", "spec_tokens": 2}, 2)):
        overrides = recipes.normalize_overrides(row, {**options, "draft_model": draft_model})
        assert json.loads(overrides["VLLM_SPEC_CONFIG"]) == {
            "method": "mtp",
            "model": draft_model,
            "num_speculative_tokens": expected_depth,
            "index_share_for_mtp_iteration": True,
        }
    assert "VLLM_SPEC_CONFIG" not in recipes.normalize_overrides(row, {"context": 820000})

    with pytest.raises(ValueError, match="requires MTP"):
        recipes.normalize_overrides(row, {"drafting": "ngram", "draft_model": draft_model})
    with pytest.raises(ValueError, match="absolute VM path"):
        recipes.normalize_overrides(row, {"draft_model": "example-mtp"})


def test_vllm_vision_preserves_catalog_limits_and_accepts_an_override() -> None:
    row = next(r for r in recipes.flat(recipes.load()) if r["id"] == "l4/qwen4-35b-a3b-orca-w4a16-vllm")
    row["env"]["VLLM_LIMIT_MM"] = '{"image":{"count":8,"width":768},"video":0}'
    default = recipes.normalize_overrides(row, {"vision": "gpu"})
    assert json.loads(default["VLLM_LIMIT_MM"]) == {"image": {"count": 8, "width": 768}, "video": 0}
    custom = recipes.normalize_overrides(row, {"vision": "gpu", "image_limit": 12})
    assert json.loads(custom["VLLM_LIMIT_MM"]) == {"image": {"count": 12, "width": 768}, "video": 0}
    disabled = recipes.normalize_overrides(row, {"vision": "none", "image_limit": 12})
    assert json.loads(disabled["VLLM_LIMIT_MM"]) == {"image": 0, "video": 0}
    for invalid in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="image_limit must be a positive integer"):
            recipes.normalize_overrides(row, {"vision": "gpu", "image_limit": invalid})


def test_normalize_overrides_clamps_614k_to_1m_and_computes_yarn() -> None:
    reg = recipes.load()
    orca = next(r for r in recipes.flat(reg) if r["id"] == "l4/qwen38-fn-orca")

    low = recipes.normalize_overrides(orca, {"context": 131072, "kv": "k8v4", "kv_resident": 8192})
    assert low["STRATA_CONTEXT"] == str(recipes.MIN_CONTEXT_FLOOR)
    assert low["STRATA_KV"] == "k8v4"
    assert low["STRATA_KV_RESIDENT"] == "8192"
    assert low["STRATA_ROPE_SCALING"] == "yarn"

    high = recipes.normalize_overrides(
        orca,
        {
            "context": 2_000_000,
            "drafting": "off",
            "vision": "gpu",
            "ple_io": "direct",
            "resident_budget_gib": 32,
            "engine_source": "build",
            "bf16_tc": True,
        },
    )
    assert high["STRATA_CONTEXT"] == str(recipes.MAX_CONTEXT_CEIL)
    assert high["STRATA_ROPE_SCALE"] == "4"
    assert high["STRATA_DRAFTING"] == "off"
    assert high["STRATA_VISION"] == "gpu"
    assert high["STRATA_PLE_IO"] == "direct"
    assert high["STRATA_RESIDENT_BUDGET_GIB"] == "32"
    assert high["STRATA_ENGINE_SOURCE"] == "build"
    assert high["STRATA_BF16_TC"] == "1"


def test_maya_recipe_pins_and_validation() -> None:
    reg = recipes.load()
    gpus, models, recs = recipes.index(reg)
    r = recs[MAYA_RECIPE_ID]
    model = models[r["model"]]
    assert r["status"] == "unmeasured"
    assert r["eta_min"] == 110
    assert gpus[r["gpu"]]["cu_per_hour"] == 6.77
    assert model["native_ctx"] == 1048576
    assert model["maya"]["context"] == 614224

    for bad_ctx in (True, 131072.0, "131072", 4095, 1048577):
        bad = copy.deepcopy(reg)
        m = next(x for x in bad["models"] if x["id"] == "glm53-flash-maya-l")
        m["maya"]["context"] = bad_ctx
        assert any("maya.context" in issue for issue in recipes.validate(bad))

    bad_pin = copy.deepcopy(reg)
    m = next(x for x in bad_pin["models"] if x["id"] == "glm53-flash-maya-l")
    m["maya"]["commit"] = "main"
    assert any("maya.commit" in issue for issue in recipes.validate(bad_pin))


def test_cli_recipes_commands() -> None:
    runner = CliRunner()
    res_check = runner.invoke(app, ["recipes", "check"])
    assert res_check.exit_code == 0
    assert f'{len(recipes.load()["recipes"])} recipes' in res_check.stdout

    res_vmenv = runner.invoke(app, ["recipes", "vmenv", MAYA_RECIPE_ID])
    assert res_vmenv.exit_code == 0
    assert "export MAYA_RESERVE_MB=2048" in res_vmenv.stdout
    assert "export MAYA_CONTEXT=614224" in res_vmenv.stdout


QWEN4_IDS = [
    f"{gpu}/qwen4-35b-a3b-orca-{tag}"
    for tag in ("33g", "31g")
    for gpu in ("l4", "a100-40g", "a100-80g-hm", "t4-hm")
]
DS_RECIPE_ID = "a100-80g-hm/dsv41-flash-ik-kt"


def test_qwen4_recipes_cover_every_gpu_and_default_to_1m_native_context() -> None:
    reg = recipes.load()
    _, _, recs = recipes.index(reg)
    for rid in QWEN4_IDS:
        assert rid in recs
        env = recipes.launch_env(reg, rid)
        assert env["ENGINE"] == "llamacpp"
        assert env["LLAMA_FLAVOR"] == "mainline"
        assert env["LLAMA_CONTEXT"] == "1048576"
        assert env["MODEL_GATE"] == "hf"
        assert env["LLAMA_RELEASE_TAG"] == "b13099"
        assert len(env["LLAMA_COMMIT"]) == 40
        assert "-ot per_layer_token_embd=CPU" in env["LLAMA_ARGS"]
    args = recipes.launch_env(reg, "l4/qwen4-35b-a3b-orca-33g")["LLAMA_ENGINE_ARGS"]
    assert "-nkvo" not in args and "--n-cpu-moe 40" in args and "-ub 128" in args
    assert "LLAMA_ENGINE_ARGS" not in recipes.launch_env(reg, "a100-40g/qwen4-35b-a3b-orca-33g")


def test_deepseek_recipe_pins_ik_llama_and_checks_disk_before_download() -> None:
    reg = recipes.load()
    env = recipes.launch_env(reg, DS_RECIPE_ID)
    assert env["ENGINE"] == "ik-llama"
    assert env["LLAMA_FLAVOR"] == "ik"
    assert env["LLAMA_CONTEXT"] == "262144"
    assert env["LLAMA_FLATTEN"] == "engram-IQ4_NL"
    assert "engram-IQ4_NL/*.gguf" in env["LLAMA_INCLUDE"]
    assert int(env["LLAMA_MIN_DISK_GIB"]) >= 208
    assert "-dple" in env["LLAMA_ARGS"].split()


def test_llama_overrides_use_native_cap_not_the_614k_floor() -> None:
    reg = recipes.load()
    row = next(r for r in recipes.flat(reg) if r["id"] == DS_RECIPE_ID)
    out = recipes.normalize_overrides(row, {"context": 131072, "kv": "q4_0", "engine_source": "build"})
    assert out == {"LLAMA_CONTEXT": "131072", "LLAMA_KV": "q4_0", "LLAMA_ENGINE_SOURCE": "build"}
    assert recipes.normalize_overrides(row, {"context": 9_999_999})["LLAMA_CONTEXT"] == "1048576"
    assert recipes.normalize_overrides(row, {"context": 10})["LLAMA_CONTEXT"] == "4096"
    assert recipes.normalize_overrides(row, {"kv": "bogus"}) == {}
    # MTP is only wired for the mainline engine
    assert "LLAMA_DRAFTING" not in recipes.normalize_overrides(row, {"drafting": "mtp"})
    q = next(r for r in recipes.flat(reg) if r["id"] == "a100-40g/qwen4-35b-a3b-orca-33g")
    assert recipes.normalize_overrides(q, {"drafting": "mtp"}) == {"LLAMA_DRAFTING": "mtp"}


def test_llama_validation_rejects_unpinned_or_unsafe_models() -> None:
    reg = recipes.load()
    for mutate, needle in (
        (lambda ll, m: ll.__setitem__("commit", "main"), "llama.commit"),
        (lambda ll, m: ll.__setitem__("flavor", "ik"), "llama.flavor"),
        (lambda ll, m: ll.__setitem__("args", ["-x", "a b; rm -rf /"]), "llama.args"),
        (lambda ll, m: ll.__setitem__("context", 2_000_000), "llama.context"),
        (lambda ll, m: ll.__setitem__("kv", "bf16"), "llama.kv"),
        (lambda ll, m: ll.__setitem__("model_file", "../x.gguf"), "llama.model_file"),
        (lambda ll, m: ll["release"].__setitem__("tag", ""), "llama.release.tag"),
        (lambda ll, m: m.__setitem__("revision", "main"), "revision"),
        (lambda ll, m: (m.__setitem__("vision", True), ll.pop("mmproj", None)), "llama.mmproj"),
    ):
        bad = copy.deepcopy(reg)
        m = next(x for x in bad["models"] if x["id"] == "qwen4-35b-a3b-orca-33g")
        mutate(m["llama"], m)
        assert any(needle in issue for issue in recipes.validate(bad)), needle
    mtp_ik = copy.deepcopy(reg)
    ds = next(x for x in mtp_ik["models"] if x["id"] == "dsv41-flash-ik-kt")
    ds["llama"]["drafting"] = "mtp"
    assert any("MTP" in issue for issue in recipes.validate(mtp_ik))


def test_llama_vmenv_renders_quoted_args_for_the_vm() -> None:
    reg = recipes.load()
    out = recipes.render_vmenv(reg, "l4/qwen4-35b-a3b-orca-33g", environ={})
    assert "export ENGINE=llamacpp" in out
    assert "export LLAMA_CONTEXT=1048576" in out
    assert "export LLAMA_ENGINE_ARGS='--n-cpu-moe 40 -ub 128'" in out
    assert "LLAMA_ARGS='-ngl 99" in out


def test_vllm_orca_recipe_pins_and_env() -> None:
    reg = recipes.load()
    env = recipes.launch_env(reg, "a100-40g/qwen4-35b-a3b-orca-w4a16-vllm")
    assert env["ENGINE"] == "vllm"
    assert env["MODEL_REPO"] == "Alefita/Qwen4-35B-A3B-Orca-W4A16-vLLM"
    assert env["MODEL_GATE"] == "hf"
    assert env["VLLM_CONTEXT"] == "1048576"
    assert env["VLLM_MAX_NUM_SEQS"] == "32"
    assert env["VLLM_TOOL_PARSER"] == "qwen4"
    assert env["VLLM_REASONING_PARSER"] == "qwen4"
    assert "cpu_offload" in env["VLLM_ENGRAM_CONFIG"]


def test_partial_llama_knob_change_preserves_placement_and_unified_context():
    row = next(r for r in recipes.flat(recipes.load()) if r['id'] == 'l4/qwen4-35b-a3b-orca-33g')
    env = recipes.normalize_overrides(row, {'ubatch': 256, 'parallel_slots': 32})
    args = env['LLAMA_ENGINE_ARGS']
    assert '--n-cpu-moe 40' in args and '-ub 256' in args
    assert '-np 32' in args and '--kv-unified-per-slot 1048576' in args
    assert '-nkvo' not in args
