"""Test trunk-based branch commands in an isolated Git repository."""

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
    _git(tmp_path, "init", "-b", "main")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "Test Engineer")
    (tmp_path / "README.md").write_text("init\n", encoding="utf-8")
    _git(tmp_path, "add", "README.md")
    _git(tmp_path, "commit", "-m", "chore: initial commit")
    return tmp_path


def test_topic_branches_start_and_finish_on_main(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    notes = gitflow.init_flow(repo)
    assert notes == ["trunk branch main exists"]

    st = gitflow.flow_status(repo)
    assert st["trunk"] == "main"
    assert st["has_trunk"] is True
    assert st["clean"] is True

    feat = gitflow.start_branch(repo, "feature", "custom-runtime")
    assert feat == "feature/custom-runtime"
    (repo / "feat.txt").write_text("hello\n", encoding="utf-8")
    _git(repo, "add", "feat.txt")
    _git(repo, "commit", "-m", "feat: add custom runtime")

    done = gitflow.finish_branch(repo, open_pr=False, local_merge=True)
    assert done["target"] == "main"
    assert gitflow.current_branch(repo) == "main"
    assert (repo / "feat.txt").exists()

    hf = gitflow.start_branch(repo, "hotfix", "fix-vram")
    assert hf == "hotfix/fix-vram"
    (repo / "hotfix.txt").write_text("patched\n", encoding="utf-8")
    _git(repo, "add", "hotfix.txt")
    _git(repo, "commit", "-m", "fix: hotfix vram guard")

    hf_done = gitflow.finish_branch(repo, open_pr=False, local_merge=True)
    assert hf_done["target"] == "main"
    assert gitflow.current_branch(repo) == "main"
    assert (repo / "hotfix.txt").exists()
    assert not gitflow.branch_exists(repo, "develop")


def test_gitflow_rejects_dirty_tree_and_bad_slug(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    gitflow.init_flow(repo)
    with pytest.raises(ValueError):
        gitflow.start_branch(repo, "feature", "Bad Spaces!")

    (repo / "dirty.txt").write_text("untracked", encoding="utf-8")
    with pytest.raises(RuntimeError, match="dirty"):
        gitflow.start_branch(repo, "feature", "valid-slug")


@pytest.mark.parametrize(
    ("branch", "kind"),
    [
        ("codex/topic", "feature"),
        ("feature/topic", "feature"),
        ("patch/topic", "patch"),
        ("release/v1.2.3", "release"),
        ("hotfix/topic", "hotfix"),
    ],
)
def test_all_topic_types_target_main(branch: str, kind: str) -> None:
    assert gitflow.GitFlowConfig().target_for_branch(branch) == (kind, "main")
