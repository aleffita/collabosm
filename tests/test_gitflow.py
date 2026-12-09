"""Tests for corporate GitFlow branch engine in an isolated temporary git repository."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from collabosm import gitflow


def _git(cwd: Path, *args: str) -> None:
    result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if result.returncode:
        pytest.fail(f"git {args!r} failed in {cwd}: {result.stderr}")


def _init_repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-b", "master")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "Test Engineer")
    (tmp_path / "README.md").write_text("init\n", encoding="utf-8")
    _git(tmp_path, "add", "README.md")
    _git(tmp_path, "commit", "-m", "chore: initial commit")
    return tmp_path


def test_gitflow_full_feature_and_hotfix_lifecycle(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    notes = gitflow.init_flow(repo)
    assert any("created branch develop" in n for n in notes)

    st = gitflow.flow_status(repo)
    assert st["has_prod"] is True
    assert st["has_dev"] is True
    assert st["clean"] is True

    # Start feature from develop
    feat = gitflow.start_branch(repo, "feature", "custom-runtime")
    assert feat == "feature/custom-runtime"
    (repo / "feat.txt").write_text("hello\n", encoding="utf-8")
    _git(repo, "add", "feat.txt")
    _git(repo, "commit", "-m", "feat: add custom runtime")

    # Local merge finishes into develop
    done = gitflow.finish_branch(repo, open_pr=False, local_merge=True)
    assert done["target"] == "develop"
    assert gitflow.current_branch(repo) == "develop"
    assert (repo / "feat.txt").exists()

    # Start hotfix from master and verify back-merge into develop
    hf = gitflow.start_branch(repo, "hotfix", "fix-vram")
    assert hf == "hotfix/fix-vram"
    (repo / "hotfix.txt").write_text("patched\n", encoding="utf-8")
    _git(repo, "add", "hotfix.txt")
    _git(repo, "commit", "-m", "fix: hotfix vram guard")

    hf_done = gitflow.finish_branch(repo, open_pr=False, local_merge=True)
    assert hf_done["target"] == "master"
    assert gitflow.current_branch(repo) == "master"
    assert (repo / "hotfix.txt").exists()
    _git(repo, "checkout", "develop")
    assert (repo / "hotfix.txt").exists()


def test_gitflow_rejects_dirty_tree_and_bad_slug(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    gitflow.init_flow(repo)
    with pytest.raises(ValueError):
        gitflow.start_branch(repo, "feature", "Bad Spaces!")

    (repo / "dirty.txt").write_text("untracked", encoding="utf-8")
    with pytest.raises(RuntimeError, match="dirty"):
        gitflow.start_branch(repo, "feature", "valid-slug")


def test_codex_branch_targets_integration() -> None:
    assert gitflow.GitFlowConfig().target_for_branch("codex/reconstruction-plan") == ("feature", "develop")
