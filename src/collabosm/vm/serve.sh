#!/usr/bin/env bash
# collabosm serve (runs ON the Colab VM).
#
#   bash /content/serve.sh          (reads /content/collabosm.env itself)
#
# Starts the OpenAI-compatible API (scripts/api_server.py) with the measured-best
# ExLlamaV3 settings, then a cloudflared quick tunnel, and writes /content/STATUS.
# scripts/up.sh chains this after bootstrap.sh; run it by hand to restart the API.
set -uo pipefail

LOG=/content/serve.log
TUNNEL_LOG=/content/tunnel.log
STATUS=/content/STATUS
KEY_FILE=/content/api-key.txt
PY=${PY:-python3}

say() { echo "[serve $(date -u +%H:%M:%S)] $*"; }
status() { echo "$*" > "$STATUS"; }

# Exported, not merely set: api_server.py reads CACHE_SIZE, CPU_CACHE_GB, GCS ... from
# its environment. A plain `source` sets them for this shell only, so the log line
# below printed the intended values while the server quietly ran on its defaults
# (262144 tokens, no pinned-RAM tier, gcs 4096).
if [[ -f /content/collabosm.env ]]; then set -a; source /content/collabosm.env; set +a; fi
: "${PORT:=8090}"

[[ -f "$KEY_FILE" ]] || $PY - <<'PY'
import pathlib, secrets
pathlib.Path("/content/api-key.txt").write_text("sk-collabosm-" + secrets.token_hex(10))
PY
KEY=$(cat "$KEY_FILE")
chmod 600 "$KEY_FILE"

# Runtime replacement belongs to the controller's PID/start-time receipt.
# Never kill processes by a broad command-name match on an attached VM.
if curl -fsS -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
  say "runtime already listening; stop it through the control plane before replacement"
  exit 1
fi

status "stage=loading"
if [ "${ENGINE:-exl3}" = "maya" ]; then
  . /content/maya.sh
  say "starting Maya for ${RECIPE:-no recipe} (${MAYA_MODEL:-Maya-L}, context ${MAYA_CONTEXT:-32768})"
  maya_start || { status "stage=serve_failed"; exit 1; }
  PROC="$MAYA_PROC"
elif [ "${ENGINE:-exl3}" = "vllm" ]; then
  . /content/vllm.sh
  say "starting vLLM for ${RECIPE:-no recipe} (${MODEL_ID:-?}, context ${VLLM_CONTEXT:-?}, max_seqs ${VLLM_MAX_NUM_SEQS:-32}, drafting ${VLLM_DRAFTING:-mtp})"
  vllm_start || { status "stage=serve_failed"; exit 1; }
  PROC="$VLLM_PROC"
elif [ "${ENGINE:-exl3}" = "llamacpp" ] || [ "${ENGINE:-exl3}" = "ik-llama" ]; then
  . /content/llamacpp.sh
  say "starting ${ENGINE} for ${RECIPE:-no recipe} (${MODEL_ID:-?}, context ${LLAMA_CONTEXT:-?}, kv ${LLAMA_KV:-?}, drafting ${LLAMA_DRAFTING:-off})"
  llama_start || { status "stage=serve_failed"; exit 1; }
  PROC="$LLAMA_PROC"
elif [ "${ENGINE:-exl3}" = "strata-qwen4" ]; then
  . /content/llamacpp.sh
  . /content/strata_qwen4.sh
  strata_qwen4_start || { status "stage=serve_failed"; exit 1; }
  PROC="$STRATA_PROC"
elif [ "${ENGINE:-exl3}" = "basalt-qwen4" ]; then
  . /content/basalt_qwen4.sh
  basalt_qwen4_start || { status "stage=serve_failed"; exit 1; }
elif [ "${ENGINE:-exl3}" = "strata-orca" ]; then
  # the OrcaRouter GGUF on Strata (strata-orca.sh): same port, key, tunnel below
  . /content/strata.sh
  . /content/strata-release-engine.sh
  . /content/strata-feed-engine.sh
  . /content/strata-orca.sh
  say "starting Strata-Orca for ${RECIPE:-no recipe} (${MODEL_ID:-?}: ${ORCA_QUANT:-?}, context ${STRATA_CONTEXT:-?}, kv ${STRATA_KV:-int8}, drafting ${STRATA_DRAFTING:-dflash2}, ple ${STRATA_PLE_IO:-mmap}, budget ${STRATA_RESIDENT_BUDGET_GIB:-full})"
  strata_orca_start || { status "stage=serve_failed"; exit 1; }
  PROC="$STRATA_ORCA_PROC"
  ORCA_WARM=1
elif [ "${ENGINE:-exl3}" = "strata" ]; then
  # Strata's own server (strata.sh): same port, same key, same tunnel below
  . /content/strata.sh
  say "starting Strata for ${RECIPE:-no recipe} (${MODEL_ID:-?}: ${STRATA_MODEL:-?}, context ${STRATA_CONTEXT:-262144}, kv ${STRATA_KV:-int8})"
  strata_start || { status "stage=serve_failed"; exit 1; }
  PROC="$STRATA_PROC"
else
  say "starting the API for ${RECIPE:-no recipe} (${MODEL_ID:-?}: cache=${CACHE_SIZE:-262144} cq=${CACHE_QUANT:-4} ccs=${CPU_CACHE_GB:-0}GB rcs=${RECURRENT_CACHE_GB:-4}GB ndt=${NDT:-4} gcs=${GCS:-4096} vision=${VISION:-0} yarn=${YARN_FACTOR:-0})"
  nohup $PY -u /content/api_server.py --port "$PORT" > "$LOG" 2>&1 &
  PROC='/content/api_server.py'
fi

RUNTIME_PID=$!
$PY - "$RUNTIME_PID" <<'PY'
import json,pathlib,sys
pid=int(sys.argv[1])
pathlib.Path('/content/.runtime-process.json').write_text(json.dumps(
    {'pid':pid,'start_ticks':pathlib.Path(f'/proc/{pid}/stat').read_text().split()[21]}))
PY

polls=120
[[ "${ENGINE:-exl3}" == "maya" ]] && polls=180  # first Maya-L expert-tier warm-up took ~8 min once
# llama.cpp mmaps the GGUF (and an Engram table of 100+ GB): the first load is disk-bound, up to 30 min
[[ "${ENGINE:-exl3}" == "llamacpp" || "${ENGINE:-exl3}" == "ik-llama" || "${ENGINE:-exl3}" == "vllm" ]] && polls=360
for _ in $(seq 1 "$polls"); do
  if [[ "${ENGINE:-exl3}" == "basalt-qwen4" ]]; then
    # Basalt can answer HTTP 200 after a failed load while the server is exiting.
    code=$(curl -fsS -m 5 "http://127.0.0.1:$PORT/health" 2>/dev/null | "$PY" -c '
import json, sys
try:
    if json.load(sys.stdin).get("loaded") is True:
        print(200)
except (ValueError, AttributeError):
    pass
' || true)
    [[ "$code" == "200" ]] && break
    kill -0 "$RUNTIME_PID" 2>/dev/null
    runtime_status=$?
  else
    code=$(curl -s -o /dev/null -w '%{http_code}' -m 5 "http://127.0.0.1:$PORT/health" || true)
    [[ "$code" == "200" ]] && break
    pgrep -f "$PROC" >/dev/null
    runtime_status=$?
  fi
  if (( runtime_status != 0 )); then
    say "!! the model server died"; tail -80 "$LOG"; status "stage=serve_failed"; exit 1
  fi
  sleep 5
done
[[ "${code:-}" == "200" ]] || { say "!! never became healthy"; tail -80 "$LOG"; status "stage=serve_timeout"; exit 1; }
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | sed 's/^/  /'
[ "${ENGINE:-exl3}" = "strata" ] && strata_warm   # its n-gram table into RAM (strata.sh)
[ "${ORCA_WARM:-}" = "1" ] && strata_orca_warm    # the Orca PLE shard into the page cache (strata-orca.sh)

URL=""
if [[ "${COLLABOSM_PUBLIC_TUNNEL:-0}" == "1" ]]; then
  $PY /content/publication.py start --runtime-port "$PORT" || say "publication unavailable; local access remains ready"
  URL=$($PY -c "import json,pathlib; p=pathlib.Path('/content/endpoint.json'); print((json.loads(p.read_text()).get('url') or '') if p.exists() else '')")
elif [[ -f /content/.publication-processes.json && -f /content/publication.py ]]; then
  # A manually enabled publication survives model reconfiguration independently.
  URL=$($PY /content/publication.py status | $PY -c "import json,sys; line=sys.stdin.read().strip(); print(json.loads(line.removeprefix('PUBLICATION ')).get('url') or '')")
fi

# Everything the frontend needs to couple, in one file: it is fetched with a single
# `colab download` (the contents API -- `colab exec` goes through the kernel and can
# hang). Written before STATUS says ready, so a reader never sees a stale URL.
$PY - "$URL" "$PORT" "${RECIPE:-}" "${MODEL_ID:-}" <<'PY'
import json, os, pathlib, re, sys, time
url, port, recipe, model = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
key = pathlib.Path("/content/api-key.txt").read_text().strip()
publication = None
p = pathlib.Path('/content/public-keys.json')
if url and p.exists():
    data = json.loads(p.read_text())
    publication = {'url': url, 'generation': data['generation']}
runtime_config = {k:os.environ[k] for k in (
    'COLLABOSM_PROFILE_ID',
    'ENGINE','MODEL_REPO','MODEL_REVISION','LLAMA_CONTEXT','LLAMA_KV','LLAMA_DRAFTING',
    'LLAMA_VISION','LLAMA_ENGINE_ARGS','VLLM_CONTEXT','VLLM_KV_DTYPE','VLLM_DRAFTING',
    'VLLM_MAX_NUM_SEQS','VLLM_MAX_BATCHED_TOKENS','VLLM_GPU_MEM_UTIL','VLLM_LIMIT_MM',
    'VLLM_MM_PROCESSOR_KWARGS','VLLM_ENGRAM_CONFIG','VLLM_EXTRA_ARGV','VLLM_SPEC_CONFIG',
    'VLLM_SPARSE_INDEXER_MAX_LOGITS_MB','VLLM_LONG_PREFILL_THRESHOLD','VLLM_KV_CACHE_LAYOUT',
    'BASALT_CONTEXT','BASALT_DISK_CACHE_MIB','BASALT_MAX_RUNNING','BASALT_SPEC','OZ_WINDOW_MODE',
    'BASALT_RUNTIME','BASALT_DIR','BASALT_MODEL_FILE','BASALT_MODEL_SHA256',
    'PYTORCH_ALLOC_CONF') if k in os.environ}
if runtime_config.get("ENGINE") == "vllm":
    log = pathlib.Path("/content/serve.log")
    if log.is_file():
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - (1 << 20)))
            layouts = re.findall(rb"Using ([A-Z]{3,5}) KV cache layout\.", stream.read(1 << 20))
        if layouts:
            runtime_config["VLLM_RESOLVED_KV_CACHE_LAYOUT"] = layouts[-1].decode("ascii")
pathlib.Path("/content/endpoint.json").write_text(json.dumps(
    {"url": url or None, "port": port, "key": key, "at": int(time.time()),
     "recipe": recipe or None, "model": model or None, 'publication': publication,
     'runtime_config': runtime_config}))
PY

if [[ -n "$URL" ]]; then
  printf '%s\n' "$URL" > /content/url.txt
  status "stage=ready url=$URL port=$PORT"
  # never the key itself: this log is read back over `colab exec`, and a key in it is a key
  # anyone holding that output can spend the box with
  say "ready: $URL   (api key in $KEY_FILE)"
else
  status "stage=ready port=$PORT"
  say "ready locally on :$PORT; public tunnel disabled or unavailable"
fi
