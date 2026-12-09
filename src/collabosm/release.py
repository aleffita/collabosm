"""Corporate release automation: SemVer, Conventional Commits, CHANGELOG, and GitHub Releases."""

from __future__ import annotations

import contextlib
import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SEMVER_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<pre>[0-9A-Za-z.-]+))?$"
)
CONVENTIONAL_RE = re.compile(
    r"^(?P<type>feat|fix|perf|refactor|build|ci|docs|style|test|chore|revert)"
    r"(?:\((?P<scope>[a-z0-9_./-]+)\))?(?P<bang>!)?:\s+(?P<desc>.+)$"
)
CHANGELOG_SECTIONS = {
    "breaking": "Breaking Changes",
    "feat": "Features",
    "fix": "Fixes",
    "perf": "Performance",
    "refactor": "Refactoring",
    "build": "Build & Runtime",
    "ci": "CI / CD",
    "docs": "Documentation",
    "other": "Other Changes",
}


@dataclass(frozen=True, slots=True)
class SemVer:
    major: int
    minor: int
    patch: int
    prerelease: str | None = None

    @classmethod
    def parse(cls, raw: str) -> SemVer:
        m = SEMVER_RE.fullmatch(raw.strip())
        if not m:
            raise ValueError(f"invalid SemVer version: {raw!r}")
        return cls(
            major=int(m.group("major")),
            minor=int(m.group("minor")),
            patch=int(m.group("patch")),
            prerelease=m.group("pre"),
        )

    def __str__(self) -> str:
        base = f"{self.major}.{self.minor}.{self.patch}"
        return f"{base}-{self.prerelease}" if self.prerelease else base

    @property
    def tag(self) -> str:
        return f"v{self}"

    @property
    def is_prerelease(self) -> bool:
        return self.prerelease is not None

    def bump(self, part: str) -> SemVer:
        p = part.strip().lower()
        if p == "major":
            return SemVer(self.major + 1, 0, 0)
        if p == "minor":
            return SemVer(self.major, self.minor + 1, 0)
        if p == "patch":
            return SemVer(self.major, self.minor, self.patch + 1)
        if p == "rc":
            if self.prerelease and self.prerelease.startswith("rc."):
                try:
                    n = int(self.prerelease.split(".", 1)[1]) + 1
                except ValueError:
                    n = 1
                return SemVer(self.major, self.minor, self.patch, f"rc.{n}")
            return SemVer(self.major, self.minor, self.patch + 1, "rc.1")
        return SemVer.parse(part)


def validate_commit_subject(subject: str) -> bool:
    """True if `subject` conforms to Conventional Commits (or standard Git merge/revert)."""
    s = subject.strip()
    if s.startswith(("Merge ", "Revert ")):
        return True
    return CONVENTIONAL_RE.fullmatch(s) is not None


def _git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def current_version(repo_root: Path) -> SemVer:
    text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    if not m:
        raise ValueError("could not find version in pyproject.toml")
    return SemVer.parse(m.group(1))


def latest_tag(repo_root: Path) -> str | None:
    res = _git(repo_root, "describe", "--tags", "--abbrev=0", "--match", "v*")
    if res.returncode != 0:
        return None
    return res.stdout.strip() or None


def collect_commits(repo_root: Path, since_ref: str | None = None) -> list[dict[str, str]]:
    rev_range = f"{since_ref}..HEAD" if since_ref else "HEAD"
    res = _git(repo_root, "log", rev_range, "--format=%H%x1f%h%x1f%s%x1f%b%x1e")
    if res.returncode != 0:
        return []
    commits: list[dict[str, str]] = []
    for entry in res.stdout.split("\x1e"):
        entry = entry.strip()
        if not entry:
            continue
        parts = entry.split("\x1f")
        if len(parts) < 3:
            continue
        commits.append(
            {
                "sha": parts[0].strip(),
                "short": parts[1].strip(),
                "subject": parts[2].strip(),
                "body": parts[3].strip() if len(parts) > 3 else "",
            }
        )
    return commits


def render_changelog_entry(
    version: SemVer,
    commits: list[dict[str, str]],
    *,
    release_date: str | None = None,
) -> str:
    date_str = release_date or datetime.now(UTC).strftime("%Y-%m-%d")
    grouped: dict[str, list[str]] = {k: [] for k in CHANGELOG_SECTIONS}

    for c in commits:
        subj = c["subject"]
        short = c["short"]
        m = CONVENTIONAL_RE.fullmatch(subj)
        if m:
            ctype = m.group("type")
            scope = m.group("scope")
            desc = m.group("desc")
            breaking = bool(m.group("bang")) or "BREAKING CHANGE:" in c.get("body", "")
            prefix = f"**{scope}:** " if scope else ""
            bullet = f"- {prefix}{desc} (`{short}`)"
            if breaking:
                grouped["breaking"].append(bullet)
            elif ctype in grouped:
                grouped[ctype].append(bullet)
            else:
                grouped["other"].append(bullet)
        else:
            grouped["other"].append(f"- {subj} (`{short}`)")

    lines = [f"## [{version.tag}] - {date_str}", ""]
    any_written = False
    for key, heading in CHANGELOG_SECTIONS.items():
        items = grouped[key]
        if not items:
            continue
        any_written = True
        lines.append(f"### {heading}")
        lines.extend(items)
        lines.append("")
    if not any_written:
        lines.append("- Maintenance release.")
        lines.append("")
    return "\n".join(lines)


def update_changelog(repo_root: Path, entry_md: str) -> Path:
    path = repo_root / "CHANGELOG.md"
    header = (
        "# Changelog\n\n"
        "All notable changes to `collabosm` are documented in this file.\n"
        "The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)\n"
        "and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).\n\n"
    )
    if not path.exists():
        path.write_text(header + entry_md, encoding="utf-8")
        return path
    existing = path.read_text(encoding="utf-8")
    marker = re.search(r"^## \[", existing, re.M)
    if marker:
        updated = existing[: marker.start()] + entry_md + "\n" + existing[marker.start() :]
    else:
        updated = existing.rstrip() + "\n\n" + entry_md
    path.write_text(updated, encoding="utf-8")
    return path


def bump_project_version(repo_root: Path, new_version: SemVer) -> list[Path]:
    """Update version strings atomically across pyproject.toml, __init__.py, and shortcut.py."""
    ver = str(new_version)
    touched: list[Path] = []

    pyproj = repo_root / "pyproject.toml"
    text = pyproj.read_text(encoding="utf-8")
    updated, count = re.subn(r'^(version\s*=\s*")([^"]+)(")', rf"\g<1>{ver}\g<3>", text, count=1, flags=re.M)
    if count != 1:
        raise RuntimeError("failed to update version in pyproject.toml")
    pyproj.write_text(updated, encoding="utf-8")
    touched.append(pyproj)

    init_py = repo_root / "src" / "collabosm" / "__init__.py"
    if init_py.is_file():
        itext = init_py.read_text(encoding="utf-8")
        iupd, ic = re.subn(r'^(__version__\s*=\s*")([^"]+)(")', rf"\g<1>{ver}\g<3>", itext, count=1, flags=re.M)
        if ic == 1:
            init_py.write_text(iupd, encoding="utf-8")
            touched.append(init_py)

    shortcut_py = repo_root / "src" / "collabosm" / "shortcut.py"
    if shortcut_py.is_file():
        stext = shortcut_py.read_text(encoding="utf-8")
        supd, sc = re.subn(
            r'("CFBundleShortVersionString":\s*")([^"]+)(")',
            rf"\g<1>{ver}\g<3>",
            stext,
            count=1,
        )
        if sc == 1:
            shortcut_py.write_text(supd, encoding="utf-8")
            touched.append(shortcut_py)

    return touched


def publish_tag(repo_root: Path, version: SemVer, *, push: bool = True) -> tuple[bool, str]:
    """Create an annotated tag; a pushed tag triggers CI checks, without publication."""
    tag = version.tag
    existing = _git(repo_root, "tag", "-l", tag)
    if existing.stdout.strip() == tag:
        return False, f"tag {tag} already exists"

    st = _git(repo_root, "status", "--porcelain")
    if st.stdout.strip():
        return False, "working tree is dirty; commit or stash changes before tagging a release"

    mk = _git(repo_root, "tag", "-a", tag, "-m", f"Release {tag}")
    if mk.returncode != 0:
        return False, f"git tag failed: {mk.stderr.strip()}"

    if push:
        ps = _git(repo_root, "push", "origin", tag)
        if ps.returncode != 0:
            return False, f"git push origin {tag} failed: {ps.stderr.strip()}"
        return True, f"created and pushed tag {tag} (triggers CI checks; does not publish a release)"
    return True, f"created local annotated tag {tag}"


def query_github_release_status(repo_root: Path, *, repo: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "version": str(current_version(repo_root)),
        "latest_tag": latest_tag(repo_root),
        "releases": [],
        "runtime_runs": [],
        "ci_runs": [],
    }
    if not shutil.which("gh"):
        return out
    repo_args = ["--repo", repo] if repo else []
    r_rel = subprocess.run(
        ["gh", "release", "list", *repo_args, "--limit", "5", "--json", "tagName,name,isPrerelease,publishedAt"],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    if r_rel.returncode == 0:
        with contextlib.suppress(ValueError):
            out["releases"] = json.loads(r_rel.stdout)
    r_runs = subprocess.run(
        [
            "gh",
            "run",
            "list",
            *repo_args,
            "--workflow",
            "checks.yml",
            "--limit",
            "5",
            "--json",
            "databaseId,status,conclusion,headBranch,createdAt,url",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    if r_runs.returncode == 0:
        with contextlib.suppress(ValueError):
            out["ci_runs"] = json.loads(r_runs.stdout)
    return out
