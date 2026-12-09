#!/usr/bin/env bash
# vLLM adapter, sourced by bootstrap.sh / serve.sh on the Colab VM only.
#
# Installs a digest-pinned nightly wheel and a hash-locked dependency set in a
# dedicated Python 3.12 environment. No floating main/nightly or source build.
# Downloads the pinned HF model revision into MODEL_DIR,
# and starts `vllm serve` on loopback :$PORT behind the box API key.

VLLM_CONTEXT=${VLLM_CONTEXT:-1048576}
VLLM_MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-32}
VLLM_MAX_BATCHED_TOKENS=${VLLM_MAX_BATCHED_TOKENS:-8192}
VLLM_GPU_MEM_UTIL=${VLLM_GPU_MEM_UTIL:-0.92}
VLLM_NIGHTLY=${VLLM_NIGHTLY:-1}
VLLM_MIN_DISK_GIB=${VLLM_MIN_DISK_GIB:-60}
VLLM_MIN_VRAM_GIB=${VLLM_MIN_VRAM_GIB:-0}
VLLM_DRAFTING=${VLLM_DRAFTING:-mtp}
VLLM_KV_DTYPE=${VLLM_KV_DTYPE:-auto}
VLLM_RUNTIME_DIR=${VLLM_RUNTIME_DIR:-/content/runtime-vllm}
VLLM_PYTHON=${VLLM_PYTHON:-$VLLM_RUNTIME_DIR/venv/bin/python}
VLLM_BIN=${VLLM_BIN:-$VLLM_RUNTIME_DIR/venv/bin/vllm}
VLLM_ARTIFACT_ID=${VLLM_ARTIFACT_ID:-vllm-qwen4-8fd55d77-cu132-py312}

vllm_cuda_compat() {
  local driver sm directory
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d '[:space:]')
  # Newer drivers use their native library. R580 can use NVIDIA's supported
  # datacenter forward-compat path; never replace the system/kernel driver.
  [ "${driver%%.*}" = 580 ] || return 0
  [ "${VLLM_CUDA_COMPAT:-auto}" != off ] || return 0
  sm=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.[:space:]')
  directory=$(python3 "${RUNTIME_ARTIFACT_TOOL:-/content/runtime_artifacts.py}" cuda-compat \
    --manifest "${RUNTIME_ARTIFACT_MANIFEST:-/content/runtime-artifacts.json}" \
    --runtime cuda-compat-13-2-59511213 --driver "$driver" --sm "$sm" \
    --cache "${RUNTIME_ARTIFACT_CACHE:-/content/.cache/collabosm/artifacts}" \
    --mirror "${RUNTIME_ARTIFACT_MIRROR:-/content/drive/MyDrive/collabosm/runtimes}" \
    --destination "$VLLM_RUNTIME_DIR/cuda-compat") || return 1
  export RUNTIME_CUDA_COMPAT_LIBDIR="$directory"
  export LD_LIBRARY_PATH="$directory${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
}

vllm_fail() { say "!! vLLM: $*"; return 1; }

vllm_check_environment() {
  "$VLLM_PYTHON" "${RUNTIME_ARTIFACT_TOOL:-/content/runtime_artifacts.py}" vllm-check \
    --manifest "${RUNTIME_ARTIFACT_MANIFEST:-/content/runtime-artifacts.json}" \
    --runtime "$VLLM_ARTIFACT_ID" --sm "$1"
}

vllm_preflight() {
  local free mib total
  [[ "$VLLM_CONTEXT" =~ ^[0-9]+$ && "$VLLM_MAX_NUM_SEQS" =~ ^[0-9]+$ && "$VLLM_MIN_DISK_GIB" =~ ^[0-9]+$ && "$VLLM_MIN_VRAM_GIB" =~ ^[0-9]+$ ]] \
    || { vllm_fail "context, concurrency, and minimum resource settings must be integers"; return 1; }
  [[ "$(uname -s)" == Linux ]] || { vllm_fail "vLLM requires Linux"; return 1; }
  command -v nvidia-smi >/dev/null || { vllm_fail "nvidia-smi is required"; return 1; }
  mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d '[:space:]')
  [[ "$mib" =~ ^[0-9]+$ ]] || { vllm_fail "GPU unavailable"; return 1; }
  total=$((mib / 1024))
  (( total >= VLLM_MIN_VRAM_GIB )) || { vllm_fail "GPU has ${total} GiB; need ${VLLM_MIN_VRAM_GIB} GiB"; return 1; }
  mkdir -p "$MODEL_DIR"
  free=$(df -Pk "$MODEL_DIR" 2>/dev/null | awk 'NR==2 {print int($4/1048576)}')
  [[ "$free" =~ ^[0-9]+$ ]] || { vllm_fail "cannot determine model disk free space"; return 1; }
  say "vLLM preflight: GPU ${total} GiB, ${free} GiB free disk (need >= ${VLLM_MIN_DISK_GIB} GiB)"
  if [ "$(cat "$MODEL_DIR/.collabosm-revision" 2>/dev/null)" != "$MODEL_REPO@$MODEL_REVISION" ] && (( free < VLLM_MIN_DISK_GIB )); then
    vllm_fail "need ${VLLM_MIN_DISK_GIB} GiB free for download; found ${free} GiB"
    return 1
  fi
}

vllm_install_runtime() (
  local t0 driver sm identity
  t0=$(date +%s)
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d '[:space:]')
  sm=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.[:space:]')
  vllm_cuda_compat || { vllm_fail "CUDA compatibility package unavailable"; return 1; }
  identity=$(python3 "${RUNTIME_ARTIFACT_TOOL:-/content/runtime_artifacts.py}" fingerprint \
    --manifest "${RUNTIME_ARTIFACT_MANIFEST:-/content/runtime-artifacts.json}" --runtime "$VLLM_ARTIFACT_ID" \
    --driver "$driver" --sm "$sm") \
    || { vllm_fail "runtime manifest invalid"; return 1; }
  if [ "$(cat "$VLLM_RUNTIME_DIR/.runtime-ready" 2>/dev/null)" = "$identity" ] && \
      [ -x "$VLLM_PYTHON" ] && "$VLLM_PYTHON" -c 'import vllm' >/dev/null 2>&1; then
    vllm_check_environment "$sm" || return 1
    say "vLLM pinned environment already ready"
    return 0
  fi
  mkdir -p "$VLLM_RUNTIME_DIR"
  python3 "${RUNTIME_ARTIFACT_TOOL:-/content/runtime_artifacts.py}" vllm-requirements \
    --manifest "${RUNTIME_ARTIFACT_MANIFEST:-/content/runtime-artifacts.json}" --runtime "$VLLM_ARTIFACT_ID" \
    --lock "${VLLM_REQUIREMENTS_LOCK:-/content/vllm-cu132-py312.lock}" \
    --driver "$driver" --sm "$sm" \
    --cache "${RUNTIME_ARTIFACT_CACHE:-/content/.cache/collabosm/artifacts}" \
    --mirror "${RUNTIME_ARTIFACT_MIRROR:-/content/drive/MyDrive/collabosm/runtimes}" \
    --destination "$VLLM_RUNTIME_DIR/requirements.lock" \
    || { vllm_fail "verified runtime artifacts unavailable or incompatible"; return 1; }
  [ -x "$VLLM_PYTHON" ] || uv venv --python 3.12 --managed-python "$VLLM_RUNTIME_DIR/venv" \
    || { vllm_fail "isolated Python environment creation failed"; return 1; }
  uv pip sync --python "$VLLM_PYTHON" --require-hashes --no-build \
    --index-strategy unsafe-best-match "$VLLM_RUNTIME_DIR/requirements.lock" \
    || { vllm_fail "hash-locked dependency install failed"; return 1; }
  python3 "${RUNTIME_ARTIFACT_TOOL:-/content/runtime_artifacts.py}" vllm-kernels \
    --manifest "${RUNTIME_ARTIFACT_MANIFEST:-/content/runtime-artifacts.json}" --runtime "$VLLM_ARTIFACT_ID" \
    --driver "$driver" --sm "$sm" \
    --cache "${RUNTIME_ARTIFACT_CACHE:-/content/.cache/collabosm/artifacts}" \
    --mirror "${RUNTIME_ARTIFACT_MIRROR:-/content/drive/MyDrive/collabosm/runtimes}" \
    --destination "$VLLM_RUNTIME_DIR/kernels.lock" \
    || { vllm_fail "verified kernel artifacts unavailable"; return 1; }
  # Upstream's minimal provider layout deliberately omits other SM dependencies
  # of the tiny shim. Install only the three hash-verified wheels; validate all
  # dependencies below with that one explicit, version-pinned exception.
  uv pip install --python "$VLLM_PYTHON" --require-hashes --no-build --no-deps \
    -r "$VLLM_RUNTIME_DIR/kernels.lock" \
    || { vllm_fail "hash-locked kernel install failed"; return 1; }
  "$VLLM_PYTHON" -c "import vllm; print('vllm', vllm.__version__)" \
    || { vllm_fail "vllm still not importable"; return 1; }
  vllm_check_environment "$sm" || return 1
  printf '%s\n' "$identity" > "$VLLM_RUNTIME_DIR/.runtime-ready"
  say "vLLM installed in $(( $(date +%s) - t0 ))s"
)

vllm_weights() {
  local want="$MODEL_REPO@$MODEL_REVISION"
  if [ -f "$MODEL_DIR/config.json" ] && [ "$(cat "$MODEL_DIR/.collabosm-revision" 2>/dev/null)" = "$want" ]; then
    say "weights already present: $want"
    return 0
  fi
  say "downloading $want -> $MODEL_DIR"
  local t0; t0=$(date +%s)
  HF_XET_HIGH_PERFORMANCE=1 "$VLLM_PYTHON" - "$MODEL_REPO" "$MODEL_REVISION" "$MODEL_DIR" <<'PY' \
    || { vllm_fail "model download failed"; return 1; }
import sys
from huggingface_hub import snapshot_download
repo, rev, d = sys.argv[1:]
p = snapshot_download(repo_id=repo, revision=rev, local_dir=d, max_workers=8)
print("  snapshot at", p)
PY
  [ -f "$MODEL_DIR/config.json" ] || { vllm_fail "no config.json after download"; return 1; }
  echo "$want" > "$MODEL_DIR/.collabosm-revision"
  say "weights in $(( $(date +%s) - t0 ))s"
}

vllm_install() {
  status "stage=runtime"
  vllm_preflight || return 1
  vllm_install_runtime || return 1
  status "stage=weights"
  vllm_weights || return 1
  say "vLLM setup complete: ctx=$VLLM_CONTEXT max_seqs=$VLLM_MAX_NUM_SEQS kv=$VLLM_KV_DTYPE drafting=$VLLM_DRAFTING"
}

vllm_start() {
  vllm_cuda_compat || { vllm_fail "CUDA compatibility package unavailable"; return 1; }
  [[ -n "${KEY:-}" ]] || { vllm_fail "API key not initialized"; return 1; }
  [ -f "$MODEL_DIR/config.json" ] || { vllm_fail "weights missing in $MODEL_DIR"; return 1; }
  local -a argv=(
    serve "$MODEL_DIR"
    --host 127.0.0.1
    --port "$PORT"
    --served-model-name "${MODEL_ID:-vllm}"
    --trust-remote-code
    --max-model-len "$VLLM_CONTEXT"
    --max-num-seqs "$VLLM_MAX_NUM_SEQS"
    --max-num-batched-tokens "$VLLM_MAX_BATCHED_TOKENS"
    --gpu-memory-utilization "$VLLM_GPU_MEM_UTIL"
    --enable-prefix-caching
  )
  if [ -n "${VLLM_LONG_PREFILL_THRESHOLD:-}" ]; then
    argv+=(--long-prefill-token-threshold "$VLLM_LONG_PREFILL_THRESHOLD" --long-prefill-token-threshold-adaptive)
  fi
  if [ -z "${VLLM_KV_CACHE_LAYOUT:-}" ]; then
    unset VLLM_KV_CACHE_LAYOUT
  fi
  if [ "$VLLM_KV_DTYPE" != "auto" ] && [ -n "$VLLM_KV_DTYPE" ]; then
    argv+=(--kv-cache-dtype "$VLLM_KV_DTYPE")
  fi
  if [ -n "${VLLM_ENGRAM_CONFIG:-}" ]; then
    argv+=(--engram-config "$VLLM_ENGRAM_CONFIG")
  fi
  if [ -n "${VLLM_LIMIT_MM:-}" ]; then
    argv+=(--limit-mm-per-prompt "$VLLM_LIMIT_MM")
  fi
  if [ -n "${VLLM_MM_PROCESSOR_KWARGS:-}" ]; then
    argv+=(--mm-processor-kwargs "$VLLM_MM_PROCESSOR_KWARGS")
  fi
  if [ -n "${VLLM_TOOL_PARSER:-}" ]; then
    argv+=(--enable-auto-tool-choice --tool-call-parser "$VLLM_TOOL_PARSER")
  fi
  if [ -n "${VLLM_REASONING_PARSER:-}" ]; then
    argv+=(--reasoning-parser "$VLLM_REASONING_PARSER")
  fi
  if [ "$VLLM_DRAFTING" != "off" ] && [ -n "${VLLM_SPEC_CONFIG:-}" ]; then
    argv+=(--speculative-config "$VLLM_SPEC_CONFIG")
  fi
  if [ -n "${VLLM_EXTRA_ARGS:-}" ]; then
    # shellcheck disable=SC2206
    argv+=($VLLM_EXTRA_ARGS)
  fi
  if [ -n "${VLLM_EXTRA_ARGV:-}" ]; then
    local -a extra=()
    mapfile -d '' -t extra < <(python3 -c 'import json,os,sys; args=json.loads(os.environ["VLLM_EXTRA_ARGV"]); assert isinstance(args,list) and all(isinstance(v,str) and "\0" not in v for v in args); sys.stdout.buffer.write(b"\0".join(v.encode() for v in args)+b"\0")')
    argv+=("${extra[@]}")
  fi
  say "starting vLLM on loopback :$PORT (ctx=$VLLM_CONTEXT max_seqs=$VLLM_MAX_NUM_SEQS drafting=$VLLM_DRAFTING)"
  ( exec nohup "$VLLM_BIN" "${argv[@]}" --api-key "$KEY" ) > "$LOG" 2>&1 &
  VLLM_PROC='vllm serve'
}
