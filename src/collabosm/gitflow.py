"""Corporate GitFlow automation (`master` + `develop` + feature/release/hotfix/patch branches)."""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


@dataclass(frozen=True, slots=True)
class GitFlowConfig:
    prod_branch: str = "master"
    dev_branch: str = "develop"
    feature_prefix: str = "feature/"
    release_prefix: str = "release/"
    hotfix_prefix: str = "hotfix/"
    patch_prefix: str = "patch/"

    def prefix_for(self, kind: str) -> str:
        mapping = {
            "feature": self.feature_prefix,
            "release": self.release_prefix,
            "hotfix": self.hotfix_prefix,
            "patch": self.patch_prefix,
        }
        if kind not in mapping:
            raise ValueError(f"unknown flow branch kind {kind!r} (expected: {', '.join(mapping)})")
        return mapping[kind]

    def base_for(self, kind: str) -> str:
        if kind == "hotfix":
            return self.prod_branch
        return self.dev_branch

    def target_for_branch(self, branch: str) -> tuple[str, str]:
        """Return (kind, pr_target_branch) for an active GitFlow branch."""
        if branch.startswith("codex/"):
            return "feature", self.dev_branch
        if branch.startswith(self.feature_prefix):
            return "feature", self.dev_branch
        if branch.startswith(self.patch_prefix):
            return "patch", self.dev_branch
        if branch.startswith(self.release_prefix):
            return "release", self.prod_branch
        if branch.startswith(self.hotfix_prefix):
            return "hotfix", self.prod_branch
        raise ValueError(
            f"branch {branch!r} is not a GitFlow work branch "
            f"({self.feature_prefix}*, {self.patch_prefix}*, {self.release_prefix}*, {self.hotfix_prefix}*)"
        )


def _git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def current_branch(repo_root: Path) -> str:
    res = _git(repo_root, "rev-parse", "--abbrev-ref", "HEAD")
    if res.returncode != 0:
        raise RuntimeError(f"git rev-parse failed: {res.stderr.strip()}")
    return res.stdout.strip()


def is_clean(repo_root: Path) -> bool:
    res = _git(repo_root, "status", "--porcelain")
    return res.returncode == 0 and not res.stdout.strip()


def branch_exists(repo_root: Path, name: str) -> bool:
    return _git(repo_root, "show-ref", "--verify", "--quiet", f"refs/heads/{name}").returncode == 0


def flow_status(repo_root: Path, cfg: GitFlowConfig | None = None) -> dict[str, Any]:
    cfg = cfg or GitFlowConfig()
    cur = current_branch(repo_root)
    branches = [
        line.strip().lstrip("* ").strip()
        for line in _git(repo_root, "branch", "--format=%(refname:short)").stdout.splitlines()
        if line.strip()
    ]
    prefixes = (cfg.feature_prefix, cfg.release_prefix, cfg.hotfix_prefix, cfg.patch_prefix, "codex/")
    work = [b for b in branches if b.startswith(prefixes)]
    return {
        "current": cur,
        "clean": is_clean(repo_root),
        "prod_branch": cfg.prod_branch,
        "dev_branch": cfg.dev_branch,
        "has_prod": cfg.prod_branch in branches,
        "has_dev": cfg.dev_branch in branches,
        "work_branches": work,
    }


def init_flow(repo_root: Path, *, push: bool = False, cfg: GitFlowConfig | None = None) -> list[str]:
    cfg = cfg or GitFlowConfig()
    if not is_clean(repo_root):
        raise RuntimeError("working tree is dirty; commit or stash before initializing GitFlow")
    notes: list[str] = []
    if not branch_exists(repo_root, cfg.prod_branch):
        raise RuntimeError(f"production branch {cfg.prod_branch!r} does not exist locally")
    if not branch_exists(repo_root, cfg.dev_branch):
        res = _git(repo_root, "branch", cfg.dev_branch, cfg.prod_branch)
        if res.returncode != 0:
            raise RuntimeError(f"failed creating {cfg.dev_branch}: {res.stderr.strip()}")
        notes.append(f"created branch {cfg.dev_branch} from {cfg.prod_branch}")
    else:
        notes.append(f"branch {cfg.dev_branch} already exists")
    if push:
        for b in (cfg.prod_branch, cfg.dev_branch):
            p = _git(repo_root, "push", "-u", "origin", b)
            if p.returncode != 0:
                raise RuntimeError(f"failed pushing {b}: {p.stderr.strip()}")
            notes.append(f"pushed {b} -> origin/{b}")
    return notes


def start_branch(
    repo_root: Path,
    kind: str,
    name: str,
    *,
    cfg: GitFlowConfig | None = None,
) -> str:
    cfg = cfg or GitFlowConfig()
    if not is_clean(repo_root):
        raise RuntimeError("working tree is dirty; commit or stash before starting a branch")
    clean_name = name.strip().lower().replace(" ", "-")
    if not SLUG_RE.fullmatch(clean_name):
        raise ValueError(f"invalid branch slug {name!r}; use lowercase alphanumeric, '.', '_' or '-'")
    prefix = cfg.prefix_for(kind)
    base = cfg.base_for(kind)
    if not branch_exists(repo_root, base):
        raise RuntimeError(f"base branch {base!r} missing locally; run `collabosm flow init` first")
    full = f"{prefix}{clean_name}"
    if branch_exists(repo_root, full):
        raise RuntimeError(f"branch {full!r} already exists")
    res = _git(repo_root, "checkout", "-b", full, base)
    if res.returncode != 0:
        raise RuntimeError(f"git checkout -b {full} {base} failed: {res.stderr.strip()}")
    return full


def finish_branch(
    repo_root: Path,
    *,
    open_pr: bool = True,
    local_merge: bool = False,
    title: str | None = None,
    cfg: GitFlowConfig | None = None,
) -> dict[str, Any]:
    """Push active GitFlow branch and open a PR (default corporate flow) or merge locally."""
    cfg = cfg or GitFlowConfig()
    if not is_clean(repo_root):
        raise RuntimeError("working tree is dirty; commit changes before finishing branch")
    branch = current_branch(repo_root)
    kind, target = cfg.target_for_branch(branch)

    if local_merge:
        c1 = _git(repo_root, "checkout", target)
        if c1.returncode != 0:
            raise RuntimeError(f"checkout {target} failed: {c1.stderr.strip()}")
        m1 = _git(repo_root, "merge", "--no-ff", branch, "-m", f"Merge branch '{branch}' into {target}")
        if m1.returncode != 0:
            raise RuntimeError(f"merge failed: {m1.stderr.strip()}")
        if kind in ("release", "hotfix") and target != cfg.dev_branch and branch_exists(repo_root, cfg.dev_branch):
            _git(repo_root, "checkout", cfg.dev_branch)
            _git(repo_root, "merge", "--no-ff", target, "-m", f"Back-merge {target} into {cfg.dev_branch}")
            _git(repo_root, "checkout", target)
        return {"mode": "local", "branch": branch, "kind": kind, "target": target}

    push = _git(repo_root, "push", "-u", "origin", branch)
    if push.returncode != 0:
        raise RuntimeError(f"git push failed: {push.stderr.strip()}")

    pr_url = None
    if open_pr:
        if not shutil.which("gh"):
            raise RuntimeError("gh CLI not found in PATH; push succeeded, open PR manually")
        slug = branch.split("/", 1)[1]
        default_prefix = {"feature": "feat", "patch": "build", "release": "chore(release)", "hotfix": "fix"}[kind]
        pr_title = title or f"{default_prefix}: {slug}"
        pr = subprocess.run(
            ["gh", "pr", "create", "--draft", "--base", target, "--head", branch, "--title", pr_title, "--fill"],
            cwd=repo_root,
            capture_output=True,
            text=True,
        )
        if pr.returncode != 0:
            raise RuntimeError(f"gh pr create failed: {(pr.stderr or pr.stdout).strip()}")
        pr_url = pr.stdout.strip()
    return {"mode": "pr", "branch": branch, "kind": kind, "target": target, "pr_url": pr_url}
