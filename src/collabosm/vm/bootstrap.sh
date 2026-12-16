#!/usr/bin/env bash
# collabosm bootstrap (runs ON the Colab VM).
#
# Two things, in the order that fails cheapest:
#   1. runtime  - ExLlamaV3, from a prebuilt wheel (default), source, or a mirror URL
#   2. weights  - the recipe's model (recipes.json), from Hugging Face at a PINNED revision
#
# Idempotent: existing, complete files are left alone, so a re-run after a VM
# hiccup costs seconds instead of 5 minutes. Each model has its own directory and a
# `.collabosm-revision` marker, so a box that once held another pack can never
# serve it under this recipe's name.
#
# Everything prints BOOTSTRAP_OK or BOOTSTRAP_FAILED at the end; scripts/up.sh polls for it
# and chains serve.sh after a successful run (exit 0), so the model loads without a second trip.
set -uo pipefail
trap 'rm -f /content/.hf-token' EXIT

fail() { echo "BOOTSTRAP_FAILED: $*"; echo "$*" > /content/STATUS; exit 1; }
say()  { echo "[boot $(date -u +%H:%M:%S)] $*"; }
status() { echo "$*" > /content/STATUS; }

if [ -f /content/collabosm_env.sh ]; then
  set -a
  . /content/collabosm_env.sh
  set +a
fi

: "${RUNTIME:=wheel}"
: "${CACHE_SIZE:=262144}"
: "${CACHE_QUANT:=4}"
: "${CPU_CACHE_GB:=0}"
: "${RECURRENT_CACHE_GB:=4}"
: "${NDT:=4}"
: "${GCS:=4096}"
: "${PORT:=8090}"
: "${VISION:=0}"
: "${YARN_FACTOR:=0}"
: "${CONCURRENCY:=1}"
: "${MTP:=1}"
: "${NGRAM:=auto}"
: "${RECIPE:=}"
: "${MODEL_GATE:=none}"

# A gated Hugging Face repo: the token provision.py uploaded for this start only.
# Sourced into this shell's environment (exported, so the downloads below see it)
# and removed as soon as the weights are in place. It is never written into
# /content/collabosm.env and never printed; a gated download with no token fails
# fast with huggingface_hub's own 401, before the big transfer.
if [ "$MODEL_GATE" = "hf" ]; then
  if [ -f /content/.hf-token ]; then
    HF_TOKEN=$(cat /content/.hf-token)
    export HF_TOKEN
    say "hugging face: signed in from /content/.hf-token (gated repo)"
  else
    say "!! MODEL_GATE=hf but /content/.hf-token is missing: a gated download will fail"
  fi
fi

MODEL_REPO=${MODEL_REPO:-turboderp/Qwen3.8-Flash-Next-exl3}
MODEL_REVISION=${MODEL_REVISION:-55a732e0c4c3d4614bc42b68493bb930d9b02c0a}
MODEL_DIR=${MODEL_DIR:-/content/exl3}
MODEL_ID=${MODEL_ID:-qwen3.8-flash-next-exl3}
export MODEL_REPO MODEL_REVISION MODEL_DIR
WHEEL_URL=${WHEEL_URL:-https://github.com/turboderp-org/exllamav3/releases/download/v1.5.1/exllamav3-1.5.1%2Bcu128.torch2.11.0-cp313-cp313-linux_x86_64.whl}
SRC_TAG=${SRC_TAG:-v1.5.1}
SRC_DIR=${SRC_DIR:-/content/exllamav3-src}

# ---------------------------------------------------------------- the image
say "image probe"
status "stage=probing"
python - <<'PY' || fail "image probe"
import json, sys
try:
    import torch
    print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda)
except Exception as e:
    raise SystemExit("torch missing: %r" % e)
PY
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader | sed 's/^/  /' || true

# ------------------------------------------------------ a Strata recipe instead
# Strata brings its own engine and server (strata.sh): the ExLlamaV3 runtime and the
# EXL3 weights below are not for it. The env block at the end is shared.
if [ "${ENGINE:-exl3}" = "maya" ]; then
  . /content/maya.sh
  maya_install || fail "Maya install (see the lines above)"
elif [ "${ENGINE:-exl3}" = "vllm" ]; then
  . /content/vllm.sh
  vllm_install || fail "vLLM install (see the lines above)"
elif [ "${ENGINE:-exl3}" = "llamacpp" ] || [ "${ENGINE:-exl3}" = "ik-llama" ]; then
  # llama.cpp family: prebuilt release engine (or a pinned compile) + GGUF at a pinned revision
  . /content/llamacpp.sh
  llama_install || fail "llama.cpp install (see the lines above)"
elif [ "${ENGINE:-exl3}" = "strata-qwen4" ]; then
  . /content/llamacpp.sh
  . /content/strata_qwen4.sh
  strata_qwen4_install || fail "Strata Qwen4 install (see the lines above)"
elif [ "${ENGINE:-exl3}" = "basalt-qwen4" ]; then
  . /content/basalt_qwen4.sh
  basalt_qwen4_install || fail "Basalt Qwen4 install (see the lines above)"
elif [ "${ENGINE:-exl3}" = "strata" ]; then
  . /content/strata.sh
  strata_install || fail "Strata install (see the lines above)"
elif [ "${ENGINE:-exl3}" = "strata-orca" ]; then
  # the OrcaRouter GGUF on Strata (release prebuilt -> signed feed -> source build)
  . /content/strata.sh
  . /content/strata-release-engine.sh
  . /content/strata-feed-engine.sh
  . /content/strata-orca.sh
  strata_orca_install || fail "Strata-Orca install (see the lines above)"
else
# ------------------------------------ ExLlamaV3: the runtime, then the weights

# ---------------------------------------------------------------- the runtime
status "stage=runtime"
if python -c "import exllamav3" 2>/dev/null; then
  say "exllamav3 already importable: $(python -c 'import exllamav3,os;print(getattr(exllamav3,"__version__","?"))' 2>/dev/null)"
else
  case "$RUNTIME" in
    wheel)
      say "installing the prebuilt wheel (no compile)"
      t0=$(date +%s)
      pip install --no-cache-dir "$WHEEL_URL" || fail "wheel install failed (ABI mismatch? probe python/torch/cuda and pick the matching release asset)"
      say "wheel installed in $(( $(date +%s) - t0 ))s"
      ;;
    source)
      say "building from source at $SRC_TAG (this costs metered minutes)"
      [ -d "$SRC_DIR/.git" ] || git clone --depth 1 --branch "$SRC_TAG" https://github.com/turboderp-org/exllamav3 "$SRC_DIR" || fail "clone"
      ( cd "$SRC_DIR" && pip install --no-cache-dir . ) || fail "source build failed"
      ;;
    *) fail "unknown RUNTIME=$RUNTIME (expected wheel|source)" ;;
  esac
  python -c "import exllamav3" || fail "exllamav3 still not importable after install"
fi
python -c "import exllamav3" || fail "exllamav3 import"

# ----------------------------------------------------------------- the weights
status "stage=weights"
want="$MODEL_REPO@$MODEL_REVISION"
if [ -f "$MODEL_DIR/config.json" ] && [ "$(cat "$MODEL_DIR/.collabosm-revision" 2>/dev/null)" = "$want" ]; then
  n=$(ls "$MODEL_DIR"/model-*-of-*.safetensors 2>/dev/null | wc -l)
  say "weights already present: $want, $n shards in $MODEL_DIR"
else
  # No marker (a pack from before markers, or a first run): snapshot_download
  # checks what is already in the directory and fetches only what is missing.
  say "downloading $want -> $MODEL_DIR"
  say "  (HF_HUB_DISABLE_XET=1 is the documented fallback when the Xet path stalls)"
  t0=$(date +%s)
  mkdir -p "$MODEL_DIR"
  # api_server's YaRN patch keeps the pack's own config as config.json.orig: put it
  # back before syncing, so the download sees the pack as it shipped and a later
  # patch starts from this revision's config, never an older one
  if [ -f "$MODEL_DIR/config.json.orig" ]; then
    mv -f "$MODEL_DIR/config.json.orig" "$MODEL_DIR/config.json"
  fi
  HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-0} python - <<PY || fail "model download"
import os
from huggingface_hub import snapshot_download
p = snapshot_download(
    repo_id=os.environ["MODEL_REPO"],
    revision=os.environ["MODEL_REVISION"],
    local_dir=os.environ["MODEL_DIR"],
    max_workers=8,
)
print("snapshot at", p)
PY
  [ -f "$MODEL_DIR/config.json" ] && echo "$want" > "$MODEL_DIR/.collabosm-revision"
  say "weights in $(( $(date +%s) - t0 ))s"
fi
[ -f "$MODEL_DIR/config.json" ] || fail "no config.json in $MODEL_DIR - the pack is incomplete"
fi   # ExLlamaV3 / Strata

# The gated token has done its job: every download of this bootstrap is behind
# us, and the key must not outlive the start it was meant for. It was never
# written into /content/collabosm.env, so this is the whole of it on the box.
if [ "$MODEL_GATE" = "hf" ] && [ -f /content/.hf-token ]; then
  rm -f /content/.hf-token
  say "removed /content/.hf-token"
fi

# ------------------------------------------------------------------ the env
# Everything serve.sh (and a later restart of it) launches with: the recipe's
# settings as up.sh resolved them, overrides included.
status "stage=env"
fixed="ENGINE RECIPE MODEL_ID MODEL_DIR MODEL_REPO MODEL_REVISION MODEL_GATE CACHE_SIZE CACHE_QUANT CPU_CACHE_GB
       RECURRENT_CACHE_GB NDT GCS PORT VISION YARN_FACTOR CONCURRENCY MTP NGRAM
       MAYA_DIR MAYA_DATA_DIR MAYA_MODEL_DIR MAYA_REPO MAYA_COMMIT MAYA_MODEL MAYA_MODEL_REPO
       MAYA_MODEL_REVISION MAYA_CONTEXT MAYA_RESERVE_MB MAYA_GPU MAYA_MIN_DISK_GIB MAYA_MIN_VRAM_GIB MAYA_ENGINE
       STRATA_DIR STRATA_REPO STRATA_COMMIT STRATA_MODEL STRATA_CUDA STRATA_BUILD STRATA_VISION
       STRATA_CONTEXT STRATA_KV STRATA_PLE_IO STRATA_RESIDENT_BUDGET_GIB STRATA_DRAFTING
       STRATA_ENGINE_SOURCE STRATA_ENGINE_VARIANT
       BASALT_RUNTIME BASALT_DIR BASALT_MODEL_FILE BASALT_MODEL_BYTES BASALT_MODEL_SHA256 BASALT_CONTEXT
       BASALT_DISK_CACHE_MIB BASALT_MAX_RUNNING BASALT_SPEC OZ_WINDOW_MODE
       RUNTIME_ARTIFACT_TOOL RUNTIME_ARTIFACT_MANIFEST RUNTIME_ARTIFACT_CACHE RUNTIME_ARTIFACT_MIRROR
       ORCA_DIR ORCA_REPO ORCA_REVISION ORCA_QUANT ORCA_MMPROJ_FILE ORCA_ARENA_GIB"
{
  for k in $fixed; do printf '%s=%q\n' "$k" "${!k-}"; done
  # and whatever else the recipe carries (EXL3_VISION_PINNED, ...), as up.sh wrote it
  if [ -f /content/collabosm_env.sh ]; then
    grep -E '^export [A-Z][A-Z0-9_]*=' /content/collabosm_env.sh | while IFS= read -r line; do
      k=${line#export }; k=${k%%=*}
      case " $(echo $fixed) RUNTIME " in *" $k "*) ;; *) printf '%s\n' "$line" ;; esac
    done
  fi
} > /content/collabosm.env
say "wrote /content/collabosm.env (recipe ${RECIPE:-none})"
du -sh "$MODEL_DIR" 2>/dev/null || true
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
echo "BOOTSTRAP_OK"
status "stage=bootstrapped"
