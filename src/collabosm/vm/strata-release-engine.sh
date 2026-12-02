#!/usr/bin/env bash
# strata-release-engine.sh — install collabosm's custom-patched Strata CUDA 12.9 runtime
# from GitHub Releases (targeted to Colab T4 sm_75, A100 sm_80, L4 sm_89) with SHA-256
# verification so Colab spends zero paid minutes compiling C++/CUDA.

STRATA_RELEASE_REPO=${STRATA_RELEASE_REPO:-aleffita/collabosm}
STRATA_RELEASE_TAG=${STRATA_RELEASE_TAG:-latest}
STRATA_RELEASE_TARGET=${STRATA_RELEASE_TARGET:-strata-colab-cuda12}

strata_release_engine_ready() {
  local meta="$STRATA_DIR/engine/BUILD.json"
  local want="${STRATA_RELEASE_REPO}@${STRATA_RELEASE_TAG}#${STRATA_RELEASE_SHA256:-auto}"
  [ -x "$STRATA_DIR/engine/strata" ] && [ -f "$meta" ] || return 1
  grep -q '"source": *"collabosm-release"' "$meta" 2>/dev/null || return 1
  [ "$(cat "$STRATA_DIR/engine/.collabosm-release" 2>/dev/null)" = "$want" ] || return 1
  "$STRATA_DIR/engine/strata" --version >/dev/null 2>&1
}

strata_release_engine_install() {
  local py="${STRATA_DIR}/terminal/.venv/bin/python"
  [ -x "$py" ] || py=$(command -v python3)
  say "engine: fetching prebuilt patched runtime from GitHub Releases (${STRATA_RELEASE_REPO} @ ${STRATA_RELEASE_TAG})"
  "$py" - "$STRATA_DIR" "$STRATA_RELEASE_REPO" "$STRATA_RELEASE_TAG" \
      "$STRATA_RELEASE_TARGET" "${STRATA_RELEASE_URL:-}" "${STRATA_RELEASE_SHA256:-}" <<'PY' || return 1
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

root, repo, tag, target, explicit_url, explicit_sha = sys.argv[1:]
eng = Path(root) / "engine"
headers = {"User-Agent": "collabosm-vm/0.2", "Accept": "application/vnd.github+json"}


def http_get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "collabosm-vm/0.2"})
    with urllib.request.urlopen(req, timeout=300) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)


asset_url = explicit_url.strip()
expected_sha = explicit_sha.strip().lower()
resolved_tag = tag

if not asset_url:
    api = (
        f"https://api.github.com/repos/{repo}/releases/latest"
        if tag == "latest"
        else f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    )
    try:
        rel = http_get_json(api)
    except urllib.error.HTTPError as exc:
        sys.exit(f"no collabosm GitHub release available at {api} (HTTP {exc.code})")
    except Exception as exc:
        sys.exit(f"could not query GitHub release {api}: {exc}")

    resolved_tag = str(rel.get("tag_name") or tag)
    assets = rel.get("assets") or []
    tar_asset = next(
        (a for a in assets if str(a.get("name", "")).startswith(target + "-") and str(a.get("name", "")).endswith(".tar.gz")),
        None,
    )
    if tar_asset is None:
        sys.exit(f"release {resolved_tag} has no asset matching {target}-*.tar.gz")
    asset_url = str(tar_asset["browser_download_url"])

    if not expected_sha:
        manifest_asset = next(
            (a for a in assets if str(a.get("name", "")) == f"{target}-manifest.json"),
            None,
        )
        if manifest_asset is not None:
            man = http_get_json(str(manifest_asset["browser_download_url"]))
            expected_sha = str((man.get("artifact") or {}).get("sha256") or "").lower()

with tempfile.TemporaryDirectory(prefix="collabosm-rel-") as tmp_str:
    tmp = Path(tmp_str)
    archive = tmp / "runtime.tar.gz"
    print(f"  downloading {asset_url}", flush=True)
    download(asset_url, archive)
    got_sha = sha256_file(archive)
    if expected_sha and got_sha != expected_sha:
        sys.exit(f"SHA-256 mismatch: expected {expected_sha}, got {got_sha}")
    print(f"  verified sha256={got_sha[:16]}... ({archive.stat().st_size / 2**20:.1f} MiB)", flush=True)

    stage = tmp / "unpack"
    stage.mkdir()
    with tarfile.open(archive, "r:gz") as tf:
        if hasattr(tarfile, "data_filter"):
            tf.extractall(stage, filter="data")
        else:
            tf.extractall(stage)

    # Locate folder containing the `strata` binary
    strata_bin = next((p for p in stage.rglob("strata") if p.is_file()), None)
    if strata_bin is None:
        sys.exit("release tarball does not contain a `strata` binary")
    src_dir = strata_bin.parent

    for exe_name in ("strata", "strata-vision"):
        p = src_dir / exe_name
        if p.is_file():
            p.chmod(0o755)

    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        [str(src_dir)] + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else [])
    )
    smoke = subprocess.run([str(strata_bin), "--version"], capture_output=True, text=True, timeout=60, env=env)
    if smoke.returncode != 0:
        sys.exit(f"prebuilt strata binary failed smoke check: {(smoke.stderr or smoke.stdout).strip()[-300:]}")
    print("  smoke ok:", (smoke.stdout.strip().splitlines() or ["strata ok"])[-1], flush=True)

    prev = Path(root) / "engine.previous"
    if eng.exists():
        shutil.rmtree(prev, ignore_errors=True)
        shutil.move(str(eng), str(prev))
    shutil.copytree(src_dir, eng)
    meta_path = eng / "BUILD.json"
    meta = {}
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except ValueError:
            meta = {}
    meta.update({"source": "collabosm-release", "release_repo": repo, "release_tag": resolved_tag, "sha256": got_sha})
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
PY
  local want="${STRATA_RELEASE_REPO}@${STRATA_RELEASE_TAG}#${STRATA_RELEASE_SHA256:-auto}"
  echo "$want" > "$STRATA_DIR/engine/.collabosm-release"
  echo "$STRATA_COMMIT" > "$STRATA_DIR/engine/.collabosm-commit"
  say "collabosm release engine installed: $("$STRATA_DIR/engine/strata" --version 2>&1 | tail -1)"
}
