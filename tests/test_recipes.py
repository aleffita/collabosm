"""Tests for recipes.json schema, 614K-1M context floor, overrides, and Maya pins."""

from __future__ import annotations

import copy

from typer.testing import CliRunner

from collabosm import recipes
from collabosm.cli import app

MAYA_RECIPE_ID = "a100-80g-hm/glm53-flash-maya-l"


def test_bundled_registry_is_valid_and_meets_614k_floor() -> None:
    reg = recipes.load()
    assert recipes.validate(reg) == []
    rows = recipes.flat(reg)
    assert len(rows) == 8
    for row in rows:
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
    assert "8 recipes" in res_check.stdout

    res_vmenv = runner.invoke(app, ["recipes", "vmenv", MAYA_RECIPE_ID])
    assert res_vmenv.exit_code == 0
    assert "export MAYA_RESERVE_MB=2048" in res_vmenv.stdout
    assert "export MAYA_CONTEXT=614224" in res_vmenv.stdout
