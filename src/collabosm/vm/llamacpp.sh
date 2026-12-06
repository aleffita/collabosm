#!/usr/bin/env bash
# llama.cpp-family adapter, sourced by bootstrap.sh / serve.sh on the Colab VM only.
#
# One script for both flavors the recipes use:
#   LLAMA_FLAVOR=mainline  ggml-org/llama.cpp   (engine "llamacpp",  e.g. Qwen4-35B-A3B)
#   LLAMA_FLAVOR=ik        ikawrakow/ik_llama.cpp (engine "ik-llama", e.g. DeepSeek-V4.1 KT quants)
#
# Engine: a prebuilt, SHA-256-checked tarball from a GitHub Release of this project
# (built off-GPU by .github/workflows/build-llama-runtime.yml, so the box pays no
# compile minutes); when that release asset is missing the pinned commit is compiled
# here against the installed CUDA toolkit (LLAMA_ENGINE_SOURCE=auto|release|build).
# Weights: huggingface_hub at the recipe's pinned revision (gated repos use the token
# bootstrap.sh exports as HF_TOKEN). The server listens on loopback behind the box key.

LLAMA_FLAVOR=${LLAMA_FLAVOR:-mainline}
LLAMA_DIR=${LLAMA_DIR:-/content/llama}
LLAMA_BIN_DIR="$LLAMA_DIR/bin"
LLAMA_SERVER="$LLAMA_BIN_DIR/llama-server"
LLAMA_ENGINE_SOURCE=${LLAMA_ENGINE_SOURCE:-build}
LLAMA_RELEASE_REPO=${LLAMA_RELEASE_REPO:-aleffita/collabosm}
LLAMA_CONTEXT=${LLAMA_CONTEXT:-32768}
LLAMA_KV=${LLAMA_KV:-q8_0}
LLAMA_DRAFTING=${LLAMA_DRAFTING:-off}
LLAMA_VISION=${LLAMA_VISION:-none}
LLAMA_MIN_DISK_GIB=${LLAMA_MIN_DISK_GIB:-60}
LLAMA_MIN_VRAM_GIB=${LLAMA_MIN_VRAM_GIB:-20}
LLAMA_DRIVE_CACHE_DIR=${LLAMA_DRIVE_CACHE_DIR:-/content/drive/MyDrive/collabosm/runtimes}

llama_fail() { say "!! llama.cpp: $*"; return 1; }

llama_preflight() {
  local free mib total
  [[ "$LLAMA_CONTEXT" =~ ^[0-9]+$ && "$LLAMA_MIN_DISK_GIB" =~ ^[0-9]+$ && "$LLAMA_MIN_VRAM_GIB" =~ ^[0-9]+$ ]] \
    || { llama_fail "context and minimum resource settings must be integers"; return 1; }
  (( LLAMA_CONTEXT >= 4096 && LLAMA_CONTEXT <= 1048576 )) || { llama_fail "context must be 4096..1048576"; return 1; }
  case "$LLAMA_ENGINE_SOURCE" in auto|release|build) ;; *) llama_fail "LLAMA_ENGINE_SOURCE must be auto, release or build"; return 1 ;; esac
  case "$LLAMA_FLAVOR" in mainline|ik) ;; *) llama_fail "LLAMA_FLAVOR must be mainline or ik"; return 1 ;; esac
  [[ "$(uname -s)" == Linux ]] || { llama_fail "requires Linux"; return 1; }
  command -v nvidia-smi >/dev/null || { llama_fail "nvidia-smi is required"; return 1; }
  mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d '[:space:]')
  [[ "$mib" =~ ^[0-9]+$ ]] || { llama_fail "GPU unavailable"; return 1; }
  total=$((mib / 1024))
  (( total >= LLAMA_MIN_VRAM_GIB )) || { llama_fail "GPU has ${total} GiB; need ${LLAMA_MIN_VRAM_GIB} GiB"; return 1; }
  mkdir -p "$MODEL_DIR" "$LLAMA_DIR"
  free=$(df -Pk "$MODEL_DIR" 2>/dev/null | awk 'NR==2 {print int($4/1048576)}')
  [[ "$free" =~ ^[0-9]+$ ]] || { llama_fail "cannot determine model disk free space"; return 1; }
  say "llama.cpp preflight: GPU ${total} GiB, ${free} GiB free disk (weights need up to ${LLAMA_MIN_DISK_GIB} GiB)"
  if [ "$(cat "$MODEL_DIR/.collabosm-revision" 2>/dev/null)" != "$(llama_want_marker)" ] && (( free < LLAMA_MIN_DISK_GIB )); then
    llama_fail "need ${LLAMA_MIN_DISK_GIB} GiB free for the download; found ${free} GiB (stopping before any bytes are fetched)"
    return 1
  fi
}

llama_want_marker() { echo "$MODEL_REPO@$MODEL_REVISION $LLAMA_INCLUDE flatten=${LLAMA_FLATTEN:-}"; }
llama_engine_marker() { echo "$LLAMA_FLAVOR@$LLAMA_COMMIT"; }

llama_engine_ready() {
  [ -x "$LLAMA_SERVER" ] || return 1
  [ "$(cat "$LLAMA_BIN_DIR/.collabosm-engine" 2>/dev/null)" = "$(llama_engine_marker)" ] || return 1
  LD_LIBRARY_PATH="$LLAMA_BIN_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$LLAMA_SERVER" --version >/dev/null 2>&1
}

llama_release_install() {
  local py; py=$(command -v python3)
  say "engine: fetching prebuilt $LLAMA_FLAVOR llama-server (${LLAMA_RELEASE_REPO} @ ${LLAMA_RELEASE_TAG}, target ${LLAMA_RELEASE_TARGET})"
  "$py" - "$LLAMA_DIR" "$LLAMA_RELEASE_REPO" "$LLAMA_RELEASE_TAG" "$LLAMA_RELEASE_TARGET" "$LLAMA_COMMIT" <<'PY' || return 1
import hashlib, json, os, shutil, subprocess, sys, tarfile, tempfile, urllib.error, urllib.request
from pathlib import Path

root, repo, tag, target, commit = sys.argv[1:]
headers = {"User-Agent": "collabosm-vm/0.3", "Accept": "application/vnd.github+json"}

def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as r:
        return json.loads(r.read().decode())

def sha256(p):
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

try:
    rel = get_json(f"https://api.github.com/repos/{repo}/releases/tags/{tag}")
except urllib.error.HTTPError as exc:
    sys.exit(f"no release {tag} in {repo} (HTTP {exc.code})")
assets = rel.get("assets") or []
tar_asset = next((a for a in assets if a["name"].startswith(target + "-") and a["name"].endswith(".tar.gz")), None)
if tar_asset is None:
    sys.exit(f"release {tag} has no asset {target}-*.tar.gz")
man_asset = next((a for a in assets if a["name"] == f"{target}-manifest.json"), None)
if man_asset is None:
    sys.exit(f"release {tag} has no {target}-manifest.json (refusing an unverifiable engine)")
man = get_json(man_asset["browser_download_url"])
if man.get("upstream_commit") != commit:
    sys.exit(f"release engine is built from {man.get('upstream_commit')}, the recipe pins {commit}")
want = str((man.get("artifact") or {}).get("sha256") or "").lower()
if not want:
    sys.exit("manifest carries no artifact sha256")
with tempfile.TemporaryDirectory(prefix="collabosm-llama-") as tmp_s:
    tmp = Path(tmp_s)
    arc = tmp / "engine.tar.gz"
    print("  downloading", tar_asset["browser_download_url"], flush=True)
    with urllib.request.urlopen(urllib.request.Request(tar_asset["browser_download_url"], headers={"User-Agent": headers["User-Agent"]}), timeout=300) as r, arc.open("wb") as out:
        shutil.copyfileobj(r, out, 1 << 20)
    got = sha256(arc)
    if got != want:
        sys.exit(f"SHA-256 mismatch: expected {want}, got {got}")
    print(f"  verified sha256={got[:16]}... ({arc.stat().st_size / 2**20:.0f} MiB)", flush=True)
    stage = tmp / "unpack"
    stage.mkdir()
    with tarfile.open(arc, "r:gz") as tf:
        tf.extractall(stage, filter="data") if hasattr(tarfile, "data_filter") else tf.extractall(stage)
    srv = next((p for p in stage.rglob("llama-server") if p.is_file()), None)
    if srv is None:
        sys.exit("tarball has no llama-server")
    src = srv.parent
    srv.chmod(0o755)
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(src) + (os.pathsep + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    smoke = subprocess.run([str(srv), "--version"], capture_output=True, text=True, timeout=120, env=env)
    if smoke.returncode != 0:
        sys.exit("prebuilt llama-server failed its smoke check: " + (smoke.stderr or smoke.stdout).strip()[-400:])
    print("  smoke ok:", ((smoke.stdout + smoke.stderr).strip().splitlines() or ["llama-server"])[-1], flush=True)
    dest = Path(root) / "bin"
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(src, dest)
PY
}

llama_pick_nvcc() {
  local c best="" best_score=-1 rel major minor score
  for c in "${LLAMA_NVCC:-}" "$(command -v nvcc 2>/dev/null || true)" /usr/local/cuda*/bin/nvcc /opt/cuda*/bin/nvcc /usr/bin/nvcc; do
    [ -n "$c" ] && [ -x "$c" ] || continue
    rel=$("$c" --version 2>/dev/null | sed -nE 's/.*release ([0-9]+)\.([0-9]+).*/\1 \2/p' | tail -1)
    [[ "$rel" =~ ^([0-9]+)[[:space:]]+([0-9]+)$ ]] || continue
    major=${BASH_REMATCH[1]}; minor=${BASH_REMATCH[2]}
    (( major == 12 || major == 13 )) || continue
    score=$((major * 100 + minor))
    if (( score > best_score )); then best_score=$score; best=$c; fi
  done
  [ -n "$best" ] || return 1
  echo "$best"
}

llama_build_install() {
  local nvcc cc arch jobs src="$LLAMA_DIR/src"
  say "engine: compiling $LLAMA_FLAVOR llama.cpp ${LLAMA_COMMIT:0:12} on this box (metered time; prefer the release engine)"
  command -v g++ >/dev/null || { llama_fail "source build needs g++ (nothing is apt-installed)"; return 1; }
  nvcc=$(llama_pick_nvcc) || { llama_fail "no CUDA 12/13 compiler found (nothing is installed)"; return 1; }
  say "CUDA compiler: $nvcc"
  if ! command -v cmake >/dev/null || ! command -v ninja >/dev/null; then
    python3 -m pip install -q cmake ninja || { llama_fail "cannot get cmake/ninja"; return 1; }
    hash -r
  fi
  if [ "$(git -C "$src" rev-parse HEAD 2>/dev/null)" != "$LLAMA_COMMIT" ]; then
    [ -d "$src/.git" ] || { rm -rf "$src"; git init -q "$src"; }
    git -C "$src" fetch -q --depth 1 "$LLAMA_REPO" "$LLAMA_COMMIT" && git -C "$src" checkout -q -f FETCH_HEAD \
      || { llama_fail "could not fetch $LLAMA_REPO@$LLAMA_COMMIT"; return 1; }
  fi
  [ "$(git -C "$src" rev-parse HEAD)" = "$LLAMA_COMMIT" ] || { llama_fail "source commit mismatch"; return 1; }
  cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.[:space:]')
  [[ "$cc" =~ ^[0-9]{2}$ ]] || { llama_fail "cannot read the GPU compute capability"; return 1; }
  arch="${cc}-real"
  jobs=$(nproc)
  ( cd "$src" && cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_NATIVE=OFF \
      -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DLLAMA_CURL=OFF -DCMAKE_CUDA_COMPILER="$nvcc" \
      -DCMAKE_CUDA_ARCHITECTURES="$arch" \
    && cmake --build build --target llama-server -j "$jobs" ) || { llama_fail "compile failed"; return 1; }
  local built; built=$(find "$src/build" -name llama-server -type f | head -1)
  [ -n "$built" ] || { llama_fail "compile produced no llama-server"; return 1; }
  rm -rf "$LLAMA_BIN_DIR"; mkdir -p "$LLAMA_BIN_DIR"
  cp "$built" "$LLAMA_BIN_DIR/llama-server"
  find "$src/build" \( -name 'libggml*.so*' -o -name 'libllama*.so*' -o -name 'libmtmd*.so*' \) -exec cp -P {} "$LLAMA_BIN_DIR/" \; 2>/dev/null || true
}

llama_drive_key() {
  local cc
  cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.[:space:]')
  [[ "$cc" =~ ^[0-9]{2}$ ]] || return 1
  echo "${LLAMA_FLAVOR}/${LLAMA_COMMIT}/sm_${cc}"
}

llama_drive_restore() {
  [ -d /content/drive/MyDrive ] || return 1
  local key src
  key=$(llama_drive_key) || return 1
  src="$LLAMA_DRIVE_CACHE_DIR/$key"
  [ -x "$src/llama-server" ] || return 1
  say "engine: restoring precompiled $LLAMA_FLAVOR from Google Drive ($key)"
  rm -rf "$LLAMA_BIN_DIR"
  cp -a "$src" "$LLAMA_BIN_DIR" || return 1
  chmod 0755 "$LLAMA_SERVER"
  LD_LIBRARY_PATH="$LLAMA_BIN_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$LLAMA_SERVER" --version >/dev/null 2>&1 || {
    rm -rf "$LLAMA_BIN_DIR"
    return 1
  }
}

llama_drive_save() {
  [ -d /content/drive/MyDrive ] || return 0
  local key dst
  key=$(llama_drive_key) || return 0
  dst="$LLAMA_DRIVE_CACHE_DIR/$key"
  say "engine: caching compiled $LLAMA_FLAVOR to Google Drive ($key)"
  mkdir -p "$(dirname "$dst")"
  rm -rf "${dst}.tmp"
  cp -a "$LLAMA_BIN_DIR" "${dst}.tmp" && rm -rf "$dst" && mv "${dst}.tmp" "$dst" || true
}

llama_install_engine() {
  if llama_engine_ready; then
    say "engine already installed: $(llama_engine_marker)"
    return 0
  fi
  if llama_drive_restore; then
    echo "$(llama_engine_marker)" > "$LLAMA_BIN_DIR/.collabosm-engine"
    say "engine ready (from Drive cache): $(LD_LIBRARY_PATH="$LLAMA_BIN_DIR" "$LLAMA_SERVER" --version 2>&1 | tail -1)"
    return 0
  fi
  case "$LLAMA_ENGINE_SOURCE" in
    release) llama_release_install || { llama_fail "release engine unavailable and LLAMA_ENGINE_SOURCE=release"; return 1; } ;;
    build)   llama_build_install || return 1; llama_drive_save ;;
    auto)
      if ! llama_release_install; then
        say "release engine unavailable; falling back to compiling the pinned commit"
        llama_build_install || return 1
        llama_drive_save
      fi ;;
  esac
  echo "$(llama_engine_marker)" > "$LLAMA_BIN_DIR/.collabosm-engine"
  llama_engine_ready || { llama_fail "installed engine fails --version"; return 1; }
  say "engine ready: $(LD_LIBRARY_PATH="$LLAMA_BIN_DIR" "$LLAMA_SERVER" --version 2>&1 | tail -1)"
}

llama_weights() {
  local want; want=$(llama_want_marker)
  if [ "$(cat "$MODEL_DIR/.collabosm-revision" 2>/dev/null)" = "$want" ] && [ -f "$MODEL_DIR/$LLAMA_MODEL_FILE" ]; then
    say "weights already present: $want"
    return 0
  fi
  say "downloading $want -> $MODEL_DIR"
  local t0; t0=$(date +%s)
  python3 -c "import hf_xet" 2>/dev/null || python3 -m pip install -q hf_xet >/dev/null 2>&1 \
    || say "  (no hf_xet: one HTTP stream per file)"
  HF_XET_HIGH_PERFORMANCE=1 python3 - "$MODEL_REPO" "$MODEL_REVISION" "$MODEL_DIR" "$LLAMA_INCLUDE" "${LLAMA_FLATTEN:-}" "$LLAMA_MODEL_FILE" <<'PY' \
    || { say "!! model download (HF_HUB_DISABLE_XET=1 is the fallback when Xet stalls)"; return 1; }
import pathlib, re, shutil, sys
from huggingface_hub import snapshot_download
repo, rev, d, include, flatten, main = sys.argv[1:]
d = pathlib.Path(d)
snapshot_download(repo_id=repo, revision=rev, local_dir=str(d), max_workers=8,
                  allow_patterns=[p for p in include.split(";") if p])
if flatten:
    sub = d / flatten
    for p in sorted(sub.glob("*.gguf")):
        shutil.move(str(p), str(d / p.name))
    shutil.rmtree(sub, ignore_errors=True)
first = d / main
if not first.is_file():
    sys.exit("missing %s after the download" % first)
m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", main)
if m:
    n = int(m.group(2))
    pat = main.replace(m.group(0), "-*-of-%s.gguf" % m.group(2))
    got = sorted(d.glob(pat))
    if len(got) != n:
        sys.exit("expected %d splits, found %d (%s)" % (n, len(got), [g.name for g in got]))
total = sum(p.stat().st_size for p in d.glob("*.gguf"))
print("  %d GGUF file(s), %.1f GB" % (len(list(d.glob("*.gguf"))), total / 1e9))
PY
  echo "$want" > "$MODEL_DIR/.collabosm-revision"
  say "weights in $(( $(date +%s) - t0 ))s"
  if [ "$LLAMA_VISION" != none ] && [ -n "${LLAMA_MMPROJ_REPO:-}" ] && [ -n "${LLAMA_MMPROJ_FILE:-}" ]; then
    local mm_want="$LLAMA_MMPROJ_REPO@${LLAMA_MMPROJ_REVISION:-main}:$LLAMA_MMPROJ_FILE"
    if [ "$(cat "$MODEL_DIR/.collabosm-mmproj" 2>/dev/null)" = "$mm_want" ] && [ -f "$MODEL_DIR/$LLAMA_MMPROJ_FILE" ]; then
      say "mmproj already present: $LLAMA_MMPROJ_FILE"
    else
      say "downloading vision projector $mm_want -> $MODEL_DIR"
      python3 - "$LLAMA_MMPROJ_REPO" "${LLAMA_MMPROJ_REVISION:-main}" "$MODEL_DIR" "$LLAMA_MMPROJ_FILE" <<'PY' \
        || { say "!! mmproj download failed"; return 1; }
import sys
from huggingface_hub import hf_hub_download
repo, rev, d, fname = sys.argv[1:]
p = hf_hub_download(repo_id=repo, revision=rev, filename=fname, local_dir=d)
print("  mmproj at", p)
PY
      echo "$mm_want" > "$MODEL_DIR/.collabosm-mmproj"
    fi
  fi
}

llama_install() {
  status "stage=runtime"
  llama_preflight || return 1
  llama_install_engine || return 1
  status "stage=weights"
  llama_weights || return 1
  say "llama.cpp setup complete: $LLAMA_FLAVOR, context $LLAMA_CONTEXT, kv $LLAMA_KV, drafting $LLAMA_DRAFTING"
}

# The exact llama-server argv, one token per line (read back by tests and the log line).
llama_argv() {
  printf '%s\n' -m "$MODEL_DIR/$LLAMA_MODEL_FILE" -c "$LLAMA_CONTEXT" --host 127.0.0.1 --port "$PORT" -a "${MODEL_ID:-llama}"
  if [ "$LLAMA_FLAVOR" = ik ]; then
    printf '%s\n' -ctk "$LLAMA_KV" -ictk "$LLAMA_KV"
  else
    printf '%s\n' -ctk "$LLAMA_KV" -ctv "$LLAMA_KV"
  fi
  # shellcheck disable=SC2086
  [ -z "${LLAMA_ARGS:-}" ] || printf '%s\n' $LLAMA_ARGS
  if [ "$LLAMA_DRAFTING" = mtp ] && [ "$LLAMA_FLAVOR" = mainline ]; then
    printf '%s\n' --spec-type draft-mtp --spec-draft-n-max 2
  fi
  if [ "$LLAMA_VISION" != none ] && [ -n "${LLAMA_MMPROJ_FILE:-}" ] && [ -f "$MODEL_DIR/$LLAMA_MMPROJ_FILE" ]; then
    printf '%s\n' --mmproj "$MODEL_DIR/$LLAMA_MMPROJ_FILE"
    if [ "$LLAMA_VISION" = cpu ]; then
      printf '%s\n' --no-mmproj-offload
    fi
  fi
  # shellcheck disable=SC2086
  [ -z "${LLAMA_ENGINE_ARGS:-}" ] || printf '%s\n' $LLAMA_ENGINE_ARGS
}

llama_start() {
  [[ -n "${KEY:-}" ]] || { llama_fail "API key not initialized"; return 1; }
  llama_engine_ready || { llama_fail "engine not installed (bootstrap did not finish)"; return 1; }
  [ -f "$MODEL_DIR/$LLAMA_MODEL_FILE" ] || { llama_fail "weights missing: $MODEL_DIR/$LLAMA_MODEL_FILE"; return 1; }
  local -a argv
  mapfile -t argv < <(llama_argv)
  say "starting llama-server ($LLAMA_FLAVOR) on loopback :$PORT: ${argv[*]}   (--api-key supplied separately)"
  ( export LD_LIBRARY_PATH="$LLAMA_BIN_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    exec nohup "$LLAMA_SERVER" "${argv[@]}" --api-key "$KEY" ) > "$LOG" 2>&1 &
  LLAMA_PROC="$LLAMA_SERVER"
}
