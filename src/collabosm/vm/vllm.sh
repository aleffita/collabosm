#!/usr/bin/env bash
# vLLM adapter, sourced by bootstrap.sh / serve.sh on the Colab VM only.
#
# Installs vLLM (nightly cp38-abi3 wheel when VLLM_NIGHTLY=1 so day-0 Qwen4 MoE
# support is present), downloads the pinned HF model revision into MODEL_DIR,
# and starts `vllm serve` on loopback :$PORT behind the box API key.

VLLM_CONTEXT=${VLLM_CONTEXT:-1131072}
VLLM_MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-32}
VLLM_MAX_BATCHED_TOKENS=${VLLM_MAX_BATCHED_TOKENS:-8192}
VLLM_GPU_MEM_UTIL=${VLLM_GPU_MEM_UTIL:-0.92}
VLLM_NIGHTLY=${VLLM_NIGHTLY:-1}
VLLM_MIN_DISK_GIB=${VLLM_MIN_DISK_GIB:-60}
VLLM_MIN_VRAM_GIB=${VLLM_MIN_VRAM_GIB:-36}
VLLM_DRAFTING=${VLLM_DRAFTING:-mtp}
VLLM_KV_DTYPE=${VLLM_KV_DTYPE:-auto}

vllm_fail() { say "!! vLLM: $*"; return 1; }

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

vllm_install_runtime() {

  git clone https://github.com/vllm-project/vllm.git
  cd vllm
  VLLM_USE_PRECOMPILED=1 uv pip install --editable . --torch-backend=auto
  vllm download-kernels
  # if python3 -c "import vllm" 2>/dev/null; then
  #   say "vllm already importable: $(python3 -c 'import vllm; print(vllm.__version__)' 2>/dev/null)"
  #   return 0
  # fi
  # local t0; t0=$(date +%s)
  # if [ "$VLLM_NIGHTLY" = "1" ]; then
  #   say "installing vLLM nightly (cp38-abi3 wheel, Qwen4 MoE support)"
  #   python3 -m pip install --no-cache-dir --upgrade --pre \
  #     --extra-index-url https://wheels.vllm.ai/nightly \
  #     vllm hf_xet || { vllm_fail "vLLM nightly pip install failed"; return 1; }
  # else
  #   say "installing vLLM from PyPI"
  #   python3 -m pip install --no-cache-dir vllm hf_xet || { vllm_fail "vLLM pip install failed"; return 1; }
  # fi
  python3 -c "import vllm; print('vllm', vllm.__version__)" || { vllm_fail "vllm still not importable"; return 1; }
  say "vLLM installed in $(( $(date +%s) - t0 ))s"
}

vllm_weights() {
  local want="$MODEL_REPO@$MODEL_REVISION"
  if [ -f "$MODEL_DIR/config.json" ] && [ "$(cat "$MODEL_DIR/.collabosm-revision" 2>/dev/null)" = "$want" ]; then
    say "weights already present: $want"
    return 0
  fi
  say "downloading $want -> $MODEL_DIR"
  local t0; t0=$(date +%s)
  HF_XET_HIGH_PERFORMANCE=1 python3 - "$MODEL_REPO" "$MODEL_REVISION" "$MODEL_DIR" <<'PY' \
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
  if [ "$VLLM_KV_DTYPE" != "auto" ] && [ -n "$VLLM_KV_DTYPE" ]; then
    argv+=(--kv-cache-dtype "$VLLM_KV_DTYPE")
  fi
  if [ -n "${VLLM_ENGRAM_CONFIG:-}" ]; then
    argv+=(--engram-config "$VLLM_ENGRAM_CONFIG")
  fi
  if [ -n "${VLLM_LIMIT_MM:-}" ]; then
    argv+=(--limit-mm-per-prompt "$VLLM_LIMIT_MM")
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
  say "starting vLLM on loopback :$PORT (ctx=$VLLM_CONTEXT max_seqs=$VLLM_MAX_NUM_SEQS drafting=$VLLM_DRAFTING)"
  ( exec nohup vllm "${argv[@]}" --api-key "$KEY" ) > "$LOG" 2>&1 &
  VLLM_PROC='vllm serve'
}
