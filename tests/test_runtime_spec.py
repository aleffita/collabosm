"""Tests for declarative runtime.toml, patch governance, and release engine scripts."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from collabosm import runtime_spec
from collabosm.cli import app
from collabosm.config import VM_DIR


def test_repo_runtime_toml_loads_and_passes_patch_check() -> None:
    root = runtime_spec.find_repo_root()
    manifest = runtime_spec.load_runtime_manifest(root / "runtime.toml")
    strata = manifest.get("strata-colab-cuda12")
    assert strata.enabled is True
    assert strata.cuda_archs == ["75", "80", "89"]
    assert strata.cmake_cuda_architectures == "75-real;80-real;89-real;89-virtual"
    assert strata.artifact_filename("v0.2.0") == "strata-colab-cuda12-0.2.0-linux-x86_64.tar.gz"

    results = runtime_spec.verify_all_patches(manifest, root, online=False)
    assert all(r.ok for r in results)


def test_patch_checker_enforces_registration_ordering_and_diff_format(tmp_path: Path) -> None:
    pdir = tmp_path / "patches" / "strata"
    pdir.mkdir(parents=True)
    valid_diff = "diff --git a/a.txt b/a.txt\n--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-old\n+new\n"
    (pdir / "0001-good-patch.patch").write_text(valid_diff, encoding="utf-8")
    (pdir / "0002-stray.patch").write_text(valid_diff, encoding="utf-8")

    target = runtime_spec.RuntimeTarget(
        id="strata-test",
        engine="strata",
        upstream_repo="https://github.com/Niko1221/Strata",
        upstream_commit="3" * 40,
        upstream_version="0.2.23",
        container_image="nvidia/cuda:12.9.1-devel-ubuntu24.04",
        cuda_archs=["75", "80", "89"],
        patch_dir="patches/strata",
        patches=["0001-good-patch.patch"],
        artifact_prefix="strata-test",
    )

    # Unregistered stray patch must fail
    res = runtime_spec.check_target_patches(target, tmp_path, online=False)
    assert not res.ok
    assert any("unregistered" in e for e in res.errors)

    # Registering both in valid ascending order passes
    target_ok = target.model_copy(update={"patches": ["0001-good-patch.patch", "0002-stray.patch"]})
    res_ok = runtime_spec.check_target_patches(target_ok, tmp_path, online=False)
    assert res_ok.ok
    assert len(res_ok.patches) == 2

    # Out-of-order patches fail
    target_order = target.model_copy(update={"patches": ["0002-stray.patch", "0001-good-patch.patch"]})
    res_order = runtime_spec.check_target_patches(target_order, tmp_path, online=False)
    assert not res_order.ok
    assert any("ascending" in e for e in res_order.errors)

    # Malformed non-diff patch fails
    (pdir / "0003-broken.patch").write_text("not a diff\n", encoding="utf-8")
    target_bad = target.model_copy(
        update={"patches": ["0001-good-patch.patch", "0002-stray.patch", "0003-broken.patch"]}
    )
    res_bad = runtime_spec.check_target_patches(target_bad, tmp_path, online=False)
    assert not res_bad.ok
    assert any("unified diff" in e for e in res_bad.errors)


def test_build_cli_targets_and_check_patches() -> None:
    runner = CliRunner()
    res_t = runner.invoke(app, ["build", "targets"])
    assert res_t.exit_code == 0
    assert "strata-colab-cuda12" in res_t.stdout

    res_p = runner.invoke(app, ["build", "check-patches"])
    assert res_p.exit_code == 0
    assert "ok:" in res_p.stdout


def test_runtime_dispatch_is_retired_without_starting_processes(monkeypatch) -> None:
    from collabosm import runtime_spec

    def forbidden(*_args, **_kwargs):
        raise AssertionError("retired runtime build must not invoke external tools")

    monkeypatch.setattr(runtime_spec.subprocess, "run", forbidden)
    target = runtime_spec.load_runtime_manifest().runtimes[0]
    rc, message = runtime_spec.dispatch_remote_runtime_build(
        target, repo="example/repo", ref="develop", tag="v0.0.0", watch=True
    )
    assert rc == 2
    assert "retired" in message


def _usable_bash() -> str | None:
    cand = shutil.which("bash")
    if not cand:
        return None
    low = cand.lower()
    if "windowsapps" in low or "\\system32\\" in low:
        return None
    try:
        chk = subprocess.run([cand, "-c", "true"], capture_output=True, timeout=5)
        return cand if chk.returncode == 0 else None
    except Exception:
        return None


BASH = _usable_bash()


@pytest.mark.skipif(BASH is None, reason="usable POSIX bash required")
def test_strata_release_engine_script_parses() -> None:
    assert BASH is not None
    res = subprocess.run(
        [BASH, "-n", "strata-release-engine.sh"],
        cwd=VM_DIR,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert res.returncode == 0, res.stderr
