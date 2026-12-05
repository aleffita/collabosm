"""Declarative runtime build manifest (`runtime.toml`), patch verification, and CUDA build helpers."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

PATCH_NAME_RE = re.compile(r"^\d{4}-[a-z0-9][a-z0-9._-]*\.patch$")
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
ARCH_RE = re.compile(r"^\d{2,3}[a-z]?$")


class RuntimeTarget(BaseModel):
    """One reproducible, patchable runtime target declared in `runtime.toml`."""

    id: str
    engine: str
    description: str = ""
    upstream_repo: str
    upstream_commit: str
    upstream_version: str
    platform: str = "linux-x86_64"
    backend: str = "cuda"
    variant: str = "cuda12"
    cuda_version: str = "12.9"
    container_image: str
    min_driver: str = "550.54"
    cuda_archs: list[str] = Field(min_length=1)
    ptx_arch: str | None = None
    build_vision: bool = True
    cmake_source_dir: str = "engine"
    vision_source_dir: str | None = None
    cmake_args: list[str] = Field(default_factory=list)
    patch_dir: str
    patches: list[str] = Field(default_factory=list)
    artifact_prefix: str
    enabled: bool = True
    # GitHub Actions workflow file that builds this target (Strata vs llama.cpp family).
    build_workflow: str = "build-runtime.yml"
    # Release tag the artifact is published under when it is not the project's latest release.
    release_tag: str | None = None
    @field_validator("upstream_commit")
    @classmethod
    def _validate_commit(cls, v: str) -> str:
        if not SHA40_RE.fullmatch(v):
            raise ValueError("upstream_commit must be a pinned 40-char lowercase SHA-1")
        return v

    @field_validator("cuda_archs")
    @classmethod
    def _validate_archs(cls, v: list[str]) -> list[str]:
        for arch in v:
            if not ARCH_RE.fullmatch(arch):
                raise ValueError(f"invalid CUDA arch {arch!r}")
        return v

    @property
    def cmake_cuda_architectures(self) -> str:
        parts = [f"{a}-real" for a in self.cuda_archs]
        ptx = self.ptx_arch or self.cuda_archs[-1]
        parts.append(f"{ptx}-virtual")
        return ";".join(parts)

    def artifact_filename(self, tag: str) -> str:
        clean_tag = tag.lstrip("v")
        return f"{self.artifact_prefix}-{clean_tag}-{self.platform}.tar.gz"


class RuntimeManifest(BaseModel):
    schema_version: int = 1
    release_repo: str = "aleffita/collabosm"
    runtimes: list[RuntimeTarget] = Field(min_length=1)

    def get(self, target_id: str) -> RuntimeTarget:
        for rt in self.runtimes:
            if rt.id == target_id:
                return rt
        available = ", ".join(r.id for r in self.runtimes)
        raise KeyError(f"unknown runtime target {target_id!r} (available: {available})")

    def enabled_targets(self) -> list[RuntimeTarget]:
        return [r for r in self.runtimes if r.enabled]


@dataclass(slots=True)
class PatchCheckResult:
    target_id: str
    ok: bool
    patches: list[dict[str, str]]
    errors: list[str]
    online_verified: bool = False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_repo_root(start: Path | None = None) -> Path:
    cur = (start or Path.cwd()).resolve()
    for cand in (cur, *cur.parents):
        if (cand / "pyproject.toml").is_file() and (cand / "runtime.toml").is_file():
            return cand
    return cur


def load_runtime_manifest(path: Path | None = None) -> RuntimeManifest:
    target = path or (find_repo_root() / "runtime.toml")
    raw = tomllib.loads(target.read_text(encoding="utf-8"))
    return RuntimeManifest.model_validate(raw)


def _is_valid_patch_content(text: str) -> bool:
    return ("diff --git " in text or "--- " in text) and "+++ " in text and "@@ " in text


def check_target_patches(
    target: RuntimeTarget,
    repo_root: Path,
    *,
    online: bool = False,
) -> PatchCheckResult:
    """Validate patch naming, registration completeness, diff format, and optionally `git apply --check`."""
    pdir = repo_root / target.patch_dir
    errors: list[str] = []
    records: list[dict[str, str]] = []

    if not pdir.is_dir():
        errors.append(f"patch directory missing: {target.patch_dir}")
        return PatchCheckResult(target.id, False, [], errors, online_verified=False)

    disk_patches = sorted(p.name for p in pdir.glob("*.patch"))
    declared = list(target.patches)

    # Check for unregistered stray .patch files
    unregistered = sorted(set(disk_patches) - set(declared))
    if unregistered:
        errors.append(f"unregistered patch file(s) in {target.patch_dir}: {', '.join(unregistered)}")

    # Check ordering, naming, presence, and unified diff content
    prev_num = 0
    for name in declared:
        if not PATCH_NAME_RE.fullmatch(name):
            errors.append(f"patch {name!r} does not match NNNN-kebab-name.patch convention")
        else:
            num = int(name[:4])
            if num <= prev_num:
                errors.append(f"patch {name!r} is out of strictly ascending numeric order")
            prev_num = num
        pfile = pdir / name
        if not pfile.is_file():
            errors.append(f"declared patch missing on disk: {target.patch_dir}/{name}")
            continue
        content = pfile.read_text(encoding="utf-8", errors="replace")
        if not _is_valid_patch_content(content):
            errors.append(f"patch {name!r} does not contain a valid unified diff")
        records.append({"name": name, "sha256": sha256_file(pfile)})

    online_ok = False
    if online and not errors and declared:
        with tempfile.TemporaryDirectory(prefix="collabosm-patch-check-") as tmp_str:
            tmp = Path(tmp_str)
            init = subprocess.run(["git", "init", "-q", str(tmp)], capture_output=True, text=True)
            fetch = subprocess.run(
                ["git", "-C", str(tmp), "fetch", "-q", "--depth", "1", target.upstream_repo, target.upstream_commit],
                capture_output=True,
                text=True,
                timeout=180,
            )
            checkout = subprocess.run(
                ["git", "-C", str(tmp), "checkout", "-q", "-f", "FETCH_HEAD"],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if init.returncode != 0 or fetch.returncode != 0 or checkout.returncode != 0:
                errors.append(
                    f"failed fetching upstream {target.upstream_repo}@{target.upstream_commit[:12]}: "
                    f"{(fetch.stderr or checkout.stderr).strip()}"
                )
            else:
                for name in declared:
                    pfile = pdir / name
                    chk = subprocess.run(
                        ["git", "-C", str(tmp), "apply", "--check", str(pfile)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    if chk.returncode != 0:
                        errors.append(f"patch {name} failed git apply --check: {chk.stderr.strip()}")
                        break
                    app_res = subprocess.run(
                        ["git", "-C", str(tmp), "apply", str(pfile)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    if app_res.returncode != 0:
                        errors.append(f"patch {name} failed git apply: {app_res.stderr.strip()}")
                        break
                else:
                    online_ok = True
    elif online and not errors and not declared:
        online_ok = True

    return PatchCheckResult(
        target_id=target.id,
        ok=not errors,
        patches=records,
        errors=errors,
        online_verified=online_ok,
    )


def verify_all_patches(
    manifest: RuntimeManifest,
    repo_root: Path,
    *,
    target_id: str | None = None,
    online: bool = False,
) -> list[PatchCheckResult]:
    targets = [manifest.get(target_id)] if target_id else list(manifest.runtimes)
    return [check_target_patches(t, repo_root, online=online) for t in targets]


def generate_runtime_build_metadata(
    target: RuntimeTarget,
    *,
    tag: str,
    tarball_path: Path,
    patches: list[dict[str, str]],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "target_id": target.id,
        "engine": target.engine,
        "tag": tag,
        "upstream_repo": target.upstream_repo,
        "upstream_commit": target.upstream_commit,
        "upstream_version": target.upstream_version,
        "platform": target.platform,
        "backend": target.backend,
        "variant": target.variant,
        "cuda_version": target.cuda_version,
        "min_driver": target.min_driver,
        "archs": [f"sm_{a}" for a in target.cuda_archs],
        "ptx_arch": f"compute_{target.ptx_arch or target.cuda_archs[-1]}",
        "patches": patches,
        "artifact": {
            "filename": tarball_path.name,
            "size": tarball_path.stat().st_size,
            "sha256": sha256_file(tarball_path),
        },
    }


def write_sha256sums(files: list[Path], dest: Path) -> Path:
    lines = [f"{sha256_file(p)}  {p.name}" for p in sorted(files, key=lambda x: x.name) if p.is_file()]
    dest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return dest


def build_python_package(repo_root: Path, out_dir: Path | None = None) -> tuple[int, list[Path]]:
    """Build wheel and sdist via `uv build` and emit SHA256SUMS.txt."""
    dist = out_dir or (repo_root / "dist")
    dist.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        ["uv", "build", "--out-dir", str(dist)],
        cwd=repo_root,
        capture_output=False,
    )
    if res.returncode != 0:
        return res.returncode, []
    built = sorted([*dist.glob("*.whl"), *dist.glob("*.tar.gz")])
    if built:
        write_sha256sums(built, dist / "SHA256SUMS.txt")
    return 0, built


def dispatch_remote_runtime_build(
    target: RuntimeTarget,
    *,
    repo: str,
    ref: str,
    tag: str,
    watch: bool = False,
) -> tuple[int, str]:
    """Dispatch `.github/workflows/build-runtime.yml` on GitHub Actions via `gh`."""
    if not shutil.which("gh"):
        return 127, "gh CLI not found in PATH"
    cmd = [
        "gh",
        "workflow",
        "run",
        target.build_workflow,
        "--repo",
        repo,
        "--ref",
        ref,
        "-f",
        f"target_id={target.id}",
        "-f",
        f"release_tag={tag}",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    out = (res.stdout or "") + (res.stderr or "")
    if res.returncode != 0:
        return res.returncode, out.strip()
    if watch:
        latest = subprocess.run(
            [
                "gh",
                "run",
                "list",
                "--repo",
                repo,
                "--workflow",
                target.build_workflow,
                "--limit",
                "1",
                "--json",
                "databaseId,url",
            ],
            capture_output=True,
            text=True,
        )
        if latest.returncode == 0:
            try:
                runs = json.loads(latest.stdout)
                if runs:
                    subprocess.run(["gh", "run", "watch", "--repo", repo, str(runs[0]["databaseId"])])
            except ValueError:
                pass
    return 0, out.strip() or f"dispatched build-runtime.yml on {repo} for {target.id} @ {ref}"
