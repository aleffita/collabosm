#!/usr/bin/env bash
# Optional Qwen4 GGUF backend. Target weights retain their original quantized
# bytes; the canonical HC execution view and MTP proposal conversion are recorded.
# This file is sourced by bootstrap/serve; it never allocates or stops a Colab VM.

STRATA_QWEN4_DIR=${STRATA_QWEN4_DIR:-/content/runtime-strata-qwen4}
STRATA_QWEN4_ARTIFACT=${STRATA_QWEN4_ARTIFACT:-strata-qwen4-0177-cu130-linux-x86_64}
STRATA_QWEN4_DRAFTING=${STRATA_QWEN4_DRAFTING:-mtp}
STRATA_QWEN4_KV_RESIDENT=${STRATA_QWEN4_KV_RESIDENT:-32768}
STRATA_QWEN4_EXPERT_CACHE=${STRATA_QWEN4_EXPERT_CACHE:-auto}
STRATA_QWEN4_RESERVE_MIB=${STRATA_QWEN4_RESERVE_MIB:-1536}
STRATA_QWEN4_PLE_IO=${STRATA_QWEN4_PLE_IO:-mmap}
STRATA_QWEN4_SPEC=${STRATA_QWEN4_SPEC:-2}
STRATA_QWEN4_PARALLEL_SLOTS=${STRATA_QWEN4_PARALLEL_SLOTS:-1}
STRATA_QWEN4_HOST_EXPERT_GIB=${STRATA_QWEN4_HOST_EXPERT_GIB:-8}
STRATA_QWEN4_TOOL=${STRATA_QWEN4_TOOL:-/content/strata_qwen4_prepare.py}

strata_qwen4_install() {
  local driver sm
  [ "${LLAMA_CONTEXT:-1048576}" = 1048576 ] || { say "!! Strata Qwen4 requires context 1048576"; return 1; }
  [ "$STRATA_QWEN4_PARALLEL_SLOTS" = 1 ] || {
    say "!! Strata Qwen4 parallel KV pooling is not qualified for 1M per request; slots were not reduced"; return 1;
  }
  [ "${MODEL_REPO:-}" = orcarouter/Qwen4-35B-A3B-abliterated-GGUF ] && \
    [ "${MODEL_REVISION:-}" = b2a21ecd9c38ee6ce71a56015c21cadd74d0a40a ] && \
    [ "${LLAMA_MODEL_FILE:-}" = Qwen4-35B-A3B-abliterated-Mix-33G.gguf ] \
    || { say "!! Strata Qwen4 requires the pinned Orca Mix-33G target"; return 1; }
  case "$STRATA_QWEN4_DRAFTING" in mtp|dflash2) ;; *) say "!! drafting must be mtp or dflash2"; return 1 ;; esac
  case "$STRATA_QWEN4_PLE_IO" in mmap|direct|ram) ;; *) say "!! invalid PLE I/O mode"; return 1 ;; esac
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d '[:space:]')
  sm=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.[:space:]')
  status "stage=runtime"
  python3 "$STRATA_QWEN4_TOOL" install --root "$STRATA_QWEN4_DIR" \
    --manifest "${RUNTIME_ARTIFACT_MANIFEST:-/content/runtime-artifacts.json}" \
    --runtime "$STRATA_QWEN4_ARTIFACT" --driver "$driver" --sm "$sm" \
    --cache "${RUNTIME_ARTIFACT_CACHE:-/content/.cache/collabosm/artifacts}" \
    --mirror "${RUNTIME_ARTIFACT_MIRROR:-/content/drive/MyDrive/collabosm/runtimes}" || return 1
  status "stage=weights"
  # Parent sources llamacpp.sh first. Its weights routine keeps the exact model.
  LLAMA_VISION=cpu
  llama_weights || return 1
  # Existing llama weight reuse can return before its projector check.
  if [ ! -f "$MODEL_DIR/${LLAMA_MMPROJ_FILE:-mmproj-BF16.gguf}" ]; then
    python3 - "$LLAMA_MMPROJ_REPO" "$LLAMA_MMPROJ_REVISION" "$LLAMA_MMPROJ_FILE" "$MODEL_DIR" <<'PY' || return 1
import sys
from huggingface_hub import hf_hub_download
repo, revision, filename, directory = sys.argv[1:]
hf_hub_download(repo_id=repo, revision=revision, filename=filename, local_dir=directory)
PY
  fi
  status "stage=preparing"
  "$STRATA_QWEN4_DIR/control/python/bin/python3" "$STRATA_QWEN4_TOOL" prepare \
    --root "$STRATA_QWEN4_DIR" --manifest "${RUNTIME_ARTIFACT_MANIFEST:-/content/runtime-artifacts.json}" \
    --runtime "$STRATA_QWEN4_ARTIFACT" --model "$MODEL_DIR/$LLAMA_MODEL_FILE" \
    --vision "$MODEL_DIR/$LLAMA_MMPROJ_FILE" --drafting "$STRATA_QWEN4_DRAFTING" \
    --kv-resident "$STRATA_QWEN4_KV_RESIDENT" --expert-cache "$STRATA_QWEN4_EXPERT_CACHE" \
    --reserve-mib "$STRATA_QWEN4_RESERVE_MIB" --ple-io "$STRATA_QWEN4_PLE_IO" \
    --host-expert-gib "$STRATA_QWEN4_HOST_EXPERT_GIB" \
    --spec "$STRATA_QWEN4_SPEC" --port "$PORT" --model-id "$MODEL_ID" \
    --cache "${RUNTIME_ARTIFACT_CACHE:-/content/.cache/collabosm/artifacts}" \
    --mirror "${RUNTIME_ARTIFACT_MIRROR:-/content/drive/MyDrive/collabosm/runtimes}" || return 1
}

strata_qwen4_start() {
  [ -n "${KEY:-}" ] || { say "!! API key is not initialized"; return 1; }
  [ -f "$STRATA_QWEN4_DIR/prepared/run.json" ] || { say "!! Strata Qwen4 is not prepared"; return 1; }
  say "starting Strata Qwen4 on loopback :$PORT (1M, vision CPU, $STRATA_QWEN4_DRAFTING)"
  (
    export STRATA_API_KEY="$KEY"
    export LD_LIBRARY_PATH="$STRATA_QWEN4_DIR/engine${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    cd "$STRATA_QWEN4_DIR/control" || exit 1
    exec nohup python/bin/python3 -u serve/server.py --engine strata \
      --config "$STRATA_QWEN4_DIR/prepared/run.json" --host 127.0.0.1 --port "$PORT" --no-fit-max-tokens
  ) > "$LOG" 2>&1 &
  STRATA_PROC='serve/server.py --engine strata'
}
