"""Replay the December L4 selection offline, without allocating a VM."""

import hashlib
import json
from pathlib import Path

from collabosm import recipes

ROOT = Path(__file__).resolve().parents[1]


def test_gwen_l4_selection_and_runtime_receipt():
    evidence = ROOT / "docs/evidence"
    record = json.loads((evidence / "gwen-l4-2026-12-17.json").read_text(encoding="utf-8"))
    selection = record["select"]
    reg = recipes.load()
    row = next(r for r in recipes.flat(reg) if r["id"] == selection["recipe"])
    env = recipes.launch_env(reg, row["id"])
    env.update(recipes.normalize_overrides(row, selection["overrides"]))
    for key in ("MODEL_REPO", "MODEL_REVISION", "ENGINE"):
        assert env[key] == record["runtime"][key]
    assert int(env["BASALT_CONTEXT"]) == record["cache_max_tokens"]
    assert int(env["BASALT_DISK_CACHE_MIB"]) == 20480
    assert int(env.get("BASALT_MAX_RUNNING", "4")) == record["serving"]
    assert int(env.get("BASALT_SPEC", "8")) == 8

    package = ROOT / "src/collabosm"
    catalog = json.loads((package / "data/runtime-artifacts.json").read_text(encoding="utf-8"))
    runtime = catalog["runtimes"][record["runtime"]["BASALT_RUNTIME"]]
    assert runtime["executable_sha256"] == record["basalt_process_sha256"]
    assert runtime["source_commit"] == record["build_source_revision"]
    patch = evidence / "basalt-ada-lone-prefill-2026-12-10.patch"
    assert hashlib.sha256(patch.read_bytes()).hexdigest() == record["build_patch_sha256"]
    adapter = (package / "vm/basalt_qwen4.sh").read_text(encoding="utf-8")
    for key in ("BASALT_MODEL_FILE", "BASALT_MODEL_SHA256", "BASALT_RUNTIME"):
        assert f"${{{key}:-{record['runtime'][key]}}}" in adapter
    assert str(record["model_size_bytes"]) in adapter
