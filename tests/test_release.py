"""Tests for SemVer, Conventional Commits validation, CHANGELOG generation, and version bumping."""

from __future__ import annotations

from pathlib import Path

import pytest

from collabosm import release


def test_semver_parse_and_bump() -> None:
    v = release.SemVer.parse("v0.2.0")
    assert str(v) == "0.2.0"
    assert v.tag == "v0.2.0"
    assert not v.is_prerelease
    assert str(v.bump("patch")) == "0.2.1"
    assert str(v.bump("minor")) == "0.3.0"
    assert str(v.bump("major")) == "1.0.0"

    rc1 = v.bump("rc")
    assert str(rc1) == "0.2.1-rc.1"
    assert rc1.is_prerelease
    assert str(rc1.bump("rc")) == "0.2.1-rc.2"

    with pytest.raises(ValueError):
        release.SemVer.parse("not-a-version")


def test_conventional_commit_validation() -> None:
    assert release.validate_commit_subject("feat(cli): add release prepare command")
    assert release.validate_commit_subject("fix!: drop legacy mock flags")
    assert release.validate_commit_subject("Merge branch 'develop' into master")
    assert not release.validate_commit_subject("WIP stuff")
    assert not release.validate_commit_subject("updated readme")


def test_changelog_generation_and_atomic_bump(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "collabosm"\nversion = "0.2.0"\n', encoding="utf-8")
    init_dir = tmp_path / "src" / "collabosm"
    init_dir.mkdir(parents=True)
    (init_dir / "__init__.py").write_text('__version__ = "0.2.0"\n', encoding="utf-8")
    (init_dir / "shortcut.py").write_text('info = {"CFBundleShortVersionString": "0.2.0"}\n', encoding="utf-8")

    nxt = release.current_version(tmp_path).bump("minor")
    touched = release.bump_project_version(tmp_path, nxt)
    assert len(touched) == 3
    assert str(release.current_version(tmp_path)) == "0.3.0"
    assert '__version__ = "0.3.0"' in (init_dir / "__init__.py").read_text(encoding="utf-8")
    assert '"0.3.0"' in (init_dir / "shortcut.py").read_text(encoding="utf-8")

    commits = [
        {"sha": "1" * 40, "short": "1111111", "subject": "feat(vm): add prebuilt release loader", "body": ""},
        {"sha": "2" * 40, "short": "2222222", "subject": "fix(server)!: enforce strict host check", "body": ""},
    ]
    entry = release.render_changelog_entry(nxt, commits, release_date="2026-12-01")
    assert "## [v0.3.0] - 2026-12-01" in entry
    assert "### Breaking Changes" in entry
    assert "### Features" in entry

    cl = release.update_changelog(tmp_path, entry)
    assert "v0.3.0" in cl.read_text(encoding="utf-8")
