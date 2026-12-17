#!/usr/bin/env bash
# Managed Basalt-Ada Qwen4 runtime adapter. Sourced by bootstrap/serve.
set -o pipefail

export BASALT_RUNTIME=${BASALT_RUNTIME:-basalt-ada-06fd7ec-sm89-qwen4}
BASALT_DIR=${BASALT_DIR:-/content/runtime-basalt-qwen4}
BASALT_MODEL_FILE=${BASALT_MODEL_FILE:-Qwen4-35B-A3B-Orca-Mix33G-vision-DFlash2.basalt}
BASALT_MODEL_BYTES=${BASALT_MODEL_BYTES:-35169052635}
BASALT_MODEL_SHA256=${BASALT_MODEL_SHA256:-8f7999db6cc4e21f10c2a3f8dadfce90be759dff8082f2156ba99e6a8a9f1791}
BASALT_CONTEXT=${BASALT_CONTEXT:-820000}
BASALT_DISK_CACHE_MIB=${BASALT_DISK_CACHE_MIB:-0}
export BASALT_MAX_RUNNING=${BASALT_MAX_RUNNING:-4}
export BASALT_SPEC=${BASALT_SPEC:-8}
BASALT_SOURCE_COMMIT=06fd7ec4c433a9f60340a9c4ed7046c27b28e1ca

basalt_qwen4_install() {
  local driver sm model="$MODEL_DIR/$BASALT_MODEL_FILE" receipt="$MODEL_DIR/.collabosm-basalt-receipt.json" stage linkage
  local cuda=${CUDA_HOME:-/usr/local/cuda-13.0}
  [ -n "${MODEL_REPO:-}" ] && [ -n "${MODEL_REVISION:-}" ] || { say "!! Basalt requires pinned MODEL_REPO and MODEL_REVISION"; return 1; }
  mkdir -p "$MODEL_DIR"

  # Qualify/install the small runtime before starting a multi-GB model transfer.
  status "stage=runtime"
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d '[:space:]')
  sm=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.[:space:]')
  python3 "${RUNTIME_ARTIFACT_TOOL:-/content/runtime_artifacts.py}" basalt --manifest "${RUNTIME_ARTIFACT_MANIFEST:-/content/runtime-artifacts.json}" --runtime "$BASALT_RUNTIME" \
    --commit "$BASALT_SOURCE_COMMIT" --driver "$driver" --sm "$sm" --destination "$BASALT_DIR" \
    --cache "${RUNTIME_ARTIFACT_CACHE:-/content/.cache/collabosm/artifacts}" \
    --mirror "${RUNTIME_ARTIFACT_MIRROR:-/content/drive/MyDrive/collabosm/runtimes}" || return 1
  [ -x "$BASALT_DIR/run-basalt.sh" ] && [ -f "$BASALT_DIR/bin/basalt" ] || { say "!! verified archive lacks run-basalt.sh or bin/basalt"; return 1; }
  linkage=$(LD_LIBRARY_PATH="/usr/lib64-nvidia:$cuda/compat:$cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    ldd "$BASALT_DIR/bin/basalt") || return 1
  if grep -q 'not found' <<<"$linkage"; then
    say "!! Basalt requires the CUDA 13 runtime libraries from the qualified Colab image"
    grep 'not found' <<<"$linkage"
    return 1
  fi
  if ! "$BASALT_DIR/run-basalt.sh" serve --help >/dev/null 2>&1; then
    python3 -m venv "$BASALT_DIR/.venv" || return 1
    "$BASALT_DIR/.venv/bin/python" -m pip install --disable-pip-version-check \
      -r "$BASALT_DIR/requirements.txt" || return 1
    "$BASALT_DIR/run-basalt.sh" serve --help >/dev/null || return 1
  fi

  # Trust a prior digest only while inode and all mutation timestamps still match.
  status "stage=weights"
  if [ -f "$model" ] && python3 - "$model" "$receipt" "$MODEL_REPO" "$MODEL_REVISION" "$BASALT_MODEL_BYTES" "$BASALT_MODEL_SHA256" <<'PY'
import json,os,sys
path,receipt,repo,revision,size,digest=sys.argv[1:]
try:
 st=os.stat(path); r=json.load(open(receipt)); saved=r['stat']
 ok=(st.st_size==int(size) and r.get('repo')==repo and r.get('revision')==revision and r.get('sha256')==digest and saved=={'dev':st.st_dev,'ino':st.st_ino,'size':st.st_size,'mtime_ns':st.st_mtime_ns,'ctime_ns':st.st_ctime_ns})
except (OSError,ValueError,KeyError,TypeError): ok=False
raise SystemExit(0 if ok else 1)
PY
  then
    say "reusing verified Basalt pack"
    return 0
  fi

  if [ -f "$model" ]; then
    [ "$(stat -c %s "$model")" = "$BASALT_MODEL_BYTES" ] && echo "$BASALT_MODEL_SHA256  $model" | sha256sum -c --status - \
      || { say "!! existing Basalt pack size/SHA-256 mismatch"; return 1; }
  else
    say "downloading pinned Basalt pack $MODEL_REPO@$MODEL_REVISION"
    [[ "$BASALT_MODEL_SHA256" =~ ^[a-f0-9]{64}$ ]] || return 1
    stage="$MODEL_DIR/.basalt-download-$BASALT_MODEL_SHA256"
    [ ! -L "$stage" ] && mkdir -m 0700 -p -- "$stage" || return 1
    # Preserve resumable HTTP ranges across failed attempts and controller restarts.
    # Xet reconstructs a file from chunks, so switching protocols mid-file is unsafe.
    if ! HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}" HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-90}" \
      python3 - "$MODEL_REPO" "$MODEL_REVISION" "$BASALT_MODEL_FILE" "$stage" <<'PY'
import re
import sys
import time
from huggingface_hub import hf_hub_download

repo, revision, name, directory = sys.argv[1:]
for attempt in range(4):
    try:
        hf_hub_download(repo_id=repo, revision=revision, filename=name, local_dir=directory)
        break
    except Exception as exc:
        response = getattr(exc, 'response', None)
        status = getattr(response, 'status_code', None)
        headers = getattr(response, 'headers', {})
        error = str(exc).lower()
        if not status and re.search(r'\b429\b', error):
            status = 429
        retry = status in (408, 429, 500, 502, 503, 504) or (
            status is None and any(part in (type(exc).__name__.lower() + error)
                                   for part in ('timeout', 'timed out', 'connection reset',
                                                'connecterror', 'remoteprotocolerror', 'readerror')))
        if not retry or attempt == 3:
            print('Basalt pack transfer failed', status or type(exc).__name__, flush=True)
            raise SystemExit(1) from None
        delay = (60 if status == 429 else 5) * 2**attempt
        retry_after = headers.get('Retry-After', '')
        reset = re.search(r'(?:^|;)\s*t=(\d+)', headers.get('RateLimit', ''))
        if retry_after.isdecimal():
            delay = max(delay, int(retry_after))
        if reset:
            delay = max(delay, int(reset[1]) + 1)
        if delay > 360:
            print('Basalt pack paused, retry window exceeds bootstrap limit', flush=True)
            raise SystemExit(1) from None
        print(f'Basalt pack transfer interrupted ({status or type(exc).__name__}), retry in {delay}s', flush=True)
        time.sleep(delay)
PY
    then say "!! Basalt transfer interrupted, staging preserved"; return 1; fi
    [ -f "$stage/$BASALT_MODEL_FILE" ] && [ "$(stat -c %s "$stage/$BASALT_MODEL_FILE")" = "$BASALT_MODEL_BYTES" ] && echo "$BASALT_MODEL_SHA256  $stage/$BASALT_MODEL_FILE" | sha256sum -c --status - \
      || { rm -f -- "$stage/$BASALT_MODEL_FILE"; say "!! downloaded Basalt pack size/SHA-256 mismatch"; return 1; }
    mv -- "$stage/$BASALT_MODEL_FILE" "$model" || return 1
  fi

  python3 - "$model" "$receipt" "$MODEL_REPO" "$MODEL_REVISION" "$BASALT_MODEL_SHA256" <<'PY'
import json,os,sys,tempfile
model,p,repo,revision,digest=sys.argv[1:]
st=os.stat(model)
fd,tmp=tempfile.mkstemp(dir=os.path.dirname(p),prefix='.basalt-receipt-')
with os.fdopen(fd,'w') as f:
 json.dump({'repo':repo,'revision':revision,'sha256':digest,'stat':{'dev':st.st_dev,'ino':st.st_ino,'size':st.st_size,'mtime_ns':st.st_mtime_ns,'ctime_ns':st.st_ctime_ns}},f); f.write('\n')
os.replace(tmp,p)
PY
}

basalt_qwen4_start() {
  local -a cache_args=()
  [ -n "${KEY_FILE:-}" ] && [ -f "$KEY_FILE" ] || { say "!! API key file missing"; return 1; }
  [ -x "$BASALT_DIR/run-basalt.sh" ] || { say "!! Basalt runtime is not installed"; return 1; }
  if [[ "$BASALT_DISK_CACHE_MIB" != 0 ]]; then
    local cache_dir="$MODEL_DIR/.basalt-conversations"
    install -d -m 0700 -- "$cache_dir" || return 1
    # Match the queue ceiling to the store. Basalt admits captures against free RAM.
    cache_args=(
      --conversation-cache-dir "$cache_dir"
      --conversation-cache-disk-mib "$BASALT_DISK_CACHE_MIB"
      --conversation-cache-disk-queue-mib "$BASALT_DISK_CACHE_MIB"
    )
  fi
  say "starting Basalt Qwen4 on loopback :$PORT (context $BASALT_CONTEXT, KV k8v5, dynamic vision, DFlash2 spec=${BASALT_SPEC:-8}, slots=${BASALT_MAX_RUNNING:-4})"
  (
    cd "$BASALT_DIR" || exit 1
    exec nohup ./run-basalt.sh serve "$MODEL_DIR/$BASALT_MODEL_FILE" --host 127.0.0.1 --port "$PORT" \
      --health-loading 503 --max-context "$BASALT_CONTEXT" --max-running "${BASALT_MAX_RUNNING:-4}" --kv k8v5 --kv-pool \
      --vision dynamic --drafter dflash2 --spec "${BASALT_SPEC:-8}" --short-read 0 --ple-io ram \
      --expert-cache auto --vram-reserve-mib 1536 --alias Qwen4 --api-key-file "$KEY_FILE" "${cache_args[@]}"
  ) > "$LOG" 2>&1 &
}
