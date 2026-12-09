from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from collabosm.config import VM_DIR
from tests.test_runtime_spec import BASH

spec = importlib.util.spec_from_file_location("strata_qwen4_prepare", VM_DIR / "strata_qwen4_prepare.py")
assert spec is not None and spec.loader is not None
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


def test_tensor_region_rejects_truncated_payload(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"abcd")
    assert prep.region_digest(source, 1, 2) == hashlib.sha256(b"bc").hexdigest()
    with pytest.raises(ValueError, match="truncated"):
        prep.region_digest(source, 2, 3)


@pytest.mark.parametrize("failure", ["", "corrupt", "quant", "missing"])
def test_trunk_verifies_merged_slices_and_original_ple_mtp(tmp_path, monkeypatch, failure):
    source, trunk = tmp_path / "source", tmp_path / "trunk"
    source.write_bytes(b"AAAABBBBPPPPMMMM")
    trunk.write_bytes(b"AAAABBBB" if failure != "corrupt" else b"XXXXBBBB")

    def tensor(name, offset, size, typ=8, shape=(4, 2)):
        return SimpleNamespace(name=name, data_offset=offset, n_bytes=size, tensor_type=typ, shape=shape)

    def field(value):
        return SimpleNamespace(contents=lambda: value)

    original = SimpleNamespace(
        fields={"general.architecture": field("qwen4exp"), "qwen4exp.block_count": field(41)},
        tensors=[tensor("merged", 0, 8), tensor("per_layer_token_embd.weight", 8, 4), tensor("blk.40.expert", 12, 4)],
    )
    target = SimpleNamespace(fields={"qwen4exp.block_count": field(40)}, tensors=[
        tensor("a", 0, 4, 12 if failure == "quant" else 8), tensor("b", 4, 4),
    ])
    if failure == "missing":
        target.tensors.pop()
    reader = SimpleNamespace(GGUFReader=lambda p: original if Path(p) == source else target)
    splitter = SimpleNamespace(merged_splits=lambda _: {"merged": [("a", 0, 1), ("b", 1, 2)]})
    monkeypatch.setattr(prep, "import_tools", lambda _: (reader, splitter))
    if failure:
        with pytest.raises(ValueError, match="payload|quantization|missing"):
            prep.verify_trunk(source, trunk, tmp_path)
    else:
        receipt = prep.verify_trunk(source, trunk, tmp_path)
        assert receipt["trunk_tensors"]["a"]["source"] == "merged"
        assert receipt["ple_original_file"]["sha256"] == hashlib.sha256(b"PPPP").hexdigest()
        assert receipt["mtp_source_tensors"]["blk.40.expert"]["sha256"] == hashlib.sha256(b"MMMM").hexdigest()


@pytest.mark.parametrize("name,allowed", [("blk.0.hc_attn_up.weight", True), ("output_hc_down.weight", True),
                                           ("blk.0.ffn_gate_exps.weight", False), ("per_layer_token_embd.weight", False),
                                           ("blk.0.attn_q.weight", False)])
def test_target_canonical_rounding_has_narrow_exception(tmp_path, name, allowed):
    receipt = tmp_path / "conversions.json"
    receipt.write_text(json.dumps({"tensors": [{"name": name, "exact": False}]}))
    if allowed:
        assert prep.validate_canonical_view(receipt)
    else:
        with pytest.raises(ValueError, match="never|unexpected"):
            prep.validate_canonical_view(receipt)


@pytest.mark.parametrize("drafting", ["mtp", "dflash2"])
def test_run_config_keeps_full_context_vision_and_exact_target_paths(tmp_path, drafting):
    vision, draft = tmp_path / "vision.gguf", tmp_path / "draft.pack"
    vision.touch()
    draft.touch()
    args = SimpleNamespace(root=tmp_path, model=tmp_path / "original.gguf", vision=vision, drafting=drafting,
                           kv_resident=32768, spec=2, reserve_mib=1536, expert_cache="auto", ple_io="mmap",
                           model_id="qwen4-35b-a3b-orca-33g", port=8090, host_expert_gib=8)
    prep.write_config(args, tmp_path, draft)
    cfg = json.loads((tmp_path / "run.json").read_text())
    argv = cfg["args"]
    assert argv[argv.index("--max-context") + 1] == "1048576"
    assert argv[argv.index("--ple-gguf") + 1] == str(args.model)
    assert cfg["vision"]["gpu"] is False
    assert cfg["host"] == "127.0.0.1" and cfg["fit_max_tokens"] is False
    assert "api_key" not in cfg
    assert "--deterministic" in argv
    assert "--no-pool" in argv
    if drafting == "dflash2":
        assert "--mtp" not in argv and argv[argv.index("--draft-tap") + 1] == "block-input"
    else:
        assert "--draft-model" not in argv and "--mtp" in argv


@pytest.mark.skipif(os.name == "nt" or BASH is None, reason="POSIX Bash required")
def test_unqualified_parallel_layout_fails_before_external_tools(tmp_path):
    result = subprocess.run([BASH, "-c", 'source "$ADAPTER"; say() { echo "$*"; }; strata_qwen4_install'],
                            env=dict(os.environ, ADAPTER=str(VM_DIR / "strata_qwen4.sh"),
                                     STRATA_QWEN4_PARALLEL_SLOTS="32"), capture_output=True, text=True)
    assert result.returncode != 0
    assert "slots were not reduced" in result.stdout
