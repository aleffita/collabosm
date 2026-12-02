# collabosm: an OrcaRouter GGUF on a source-built Strata, the documented manual path. Sourced by
# bootstrap.sh and serve.sh, which define say, status, fail, PORT and (serve.sh) LOG and KEY.
#
# orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF is a gated Hugging Face repository: provision.py
# uploads the controller's own token for the start (a file, never a command line), and
# bootstrap.sh deletes it once the downloads are done. Strata's setup menu does not offer the
# model, but the engine runs it through a documented procedure (Strata docs/ORCA.md, checked
# against the pinned tag): tools/iq_pack.py --compat-bf16 packs the GGUF -- the quantized
# hyper-connection, small-attention and PLE projections are expanded to BF16; the experts and the
# 28.8 GB n-gram table keep their bytes -- and a hand-written run config points the engine at the
# first shard for both the model and the PLE table. What collabosm adds: the pinned checkout and
# revision, the gated download, the DFlash2 drafter prepared with Strata's own pinned tools (the
# target model verifies every draft, so the answers stay the model's own), the exact-routing
# switches, and the server behind the box's key, passed in the environment, not argv.
#
# The card decides the memory mode (the recipe's env): STRATA_RESIDENT_BUDGET_GIB limits how much
# of the expert arena the RAM copies (the rest is read through the OS file cache); unset means the
# engine's full arena, which wants about ORCA_ARENA_GIB GiB of free RAM beside the PLE table.

STRATA_DIR=${STRATA_DIR:-/content/strata-orca}     # the checkout, its .venv and the engine build
ORCA_DIR=${ORCA_DIR:-/content/orca}                # this model's folder: weights, pack, drafter, config
ORCA_QUANT=${ORCA_QUANT:-IQ3_XXS}
ORCA_ARENA_GIB=${ORCA_ARENA_GIB:-49.8}
STRATA_DRAFTING=${STRATA_DRAFTING:-dflash2}
STRATA_PLE_IO=${STRATA_PLE_IO:-mmap}
STRATA_CUDA=${STRATA_CUDA:-auto}
STRATA_BUILD=1                                     # the fallback when the ready-made engine cannot be had
STRATA_ENGINE_SOURCE=${STRATA_ENGINE_SOURCE:-release} # release: collabosm GitHub Release; feed: Strata feed; build: source compile
ORCA_CONFIG=""                                     # where strata_orca_write_config puts the run config

# The gated GGUF (and the image encoder) first: a refused download must be discovered before the
# engine is compiled, not after. Files land as real copies (local_dir + allow_patterns), exactly
# where docs/ORCA.md says to point the packer: the shard name is what finds its siblings.
orca_weights() {
  local models="$ORCA_DIR/models"
  local want="$ORCA_REPO@$ORCA_REVISION $ORCA_QUANT vision=${STRATA_VISION:-none}"
  if [ "$(cat "$models/.collabosm-revision" 2>/dev/null)" = "$want" ]; then
    say "weights already present: $want"
    return 0
  fi
  if [ ! -f /content/.hf-token ]; then
    say "!! the Orca GGUF is a gated repo and /content/.hf-token is not on the box: accept the"
    say "   model's terms on Hugging Face and sign in on the controller (hf auth login), then start again"
    return 1
  fi
  say "downloading $want -> $models (gated, with the session's HF token)"
  local t0; t0=$(date +%s)
  mkdir -p "$models"
  HF_XET_HIGH_PERFORMANCE=1 python - "$ORCA_REPO" "$ORCA_REVISION" "$models" "$ORCA_QUANT" \
      "${ORCA_MMPROJ_FILE:-}" "${STRATA_VISION:-none}" <<'PY' || { say "!! model download (HF_HUB_DISABLE_XET=1 is the fallback when Xet stalls)"; return 1; }
import pathlib, sys
from huggingface_hub import snapshot_download
repo, rev, models, quant, mmproj, vision = sys.argv[1:]
models = pathlib.Path(models)
patterns = ["*-%s-0*of*.gguf" % quant] + ([mmproj] if vision != "none" and mmproj else [])
snapshot_download(repo_id=repo, revision=rev, local_dir=str(models), max_workers=8,
                  allow_patterns=patterns)
got = sorted(models.glob("*-%s-0*of*.gguf" % quant))
if len(got) < 2:
    sys.exit("expected the %s shards beside each other, found %s" % (quant, [p.name for p in got]))
for p in got:
    p.with_name(p.name + ".done").write_text("collabosm " + rev)
    print("  %s  %.1f GB" % (p.name, p.stat().st_size / 1e9))
if vision != "none" and mmproj:
    mp = models / mmproj
    if not mp.is_file():
        sys.exit("the image encoder %s did not arrive" % mmproj)
    mp.with_name(mp.name + ".done").write_text("collabosm " + rev)
    print("  %s  %.1f GB" % (mp.name, mp.stat().st_size / 1e9))
PY
  echo "$want" > "$models/.collabosm-revision"
  say "weights in $(( $(date +%s) - t0 ))s"
}

# The pack: --compat-bf16 over the first shard (iq_pack finds the rest by name) and the tokenizer
# exported from the GGUF. iq_pack is resumable inside its run; the mark skips a finished pack.
orca_pack() {
  local py="$STRATA_DIR/terminal/.venv/bin/python"
  local first
  first=$(ls "$ORCA_DIR"/models/*-"$ORCA_QUANT"-00001-of-*.gguf 2>/dev/null | head -1)
  [ -n "$first" ] || { say "!! no $ORCA_QUANT shard 1 under $ORCA_DIR/models"; return 1; }
  local pack_dir="$ORCA_DIR/packs/main"
  if [ -f "$pack_dir/index.txt" ] && [ -f "$pack_dir/native_experts.txt" ] \
     && [ -f "$pack_dir/tokenizer/vocab.json" ]; then
    say "pack already present: $pack_dir"
    return 0
  fi
  say "packing $ORCA_QUANT --compat-bf16 (minutes; the experts and the PLE table keep their bytes)"
  local t0; t0=$(date +%s)
  mkdir -p "$pack_dir"
  ( cd "$STRATA_DIR/terminal" && "$py" tools/iq_pack.py --gguf "$first" \
      --out "$pack_dir" --compat-bf16 ) || { say "!! iq_pack --compat-bf16 failed"; return 1; }
  [ -f "$pack_dir/tokenizer/vocab.json" ] || { say "!! the pack has no tokenizer"; return 1; }
  say "pack in $(( $(date +%s) - t0 ))s"
}

# The drafter. First choice: Strata's OWN tuned DFlash2 pack from the signed update feed
# (qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack, 324 MiB, Apache-2.0, the bytes the
# drafter was measured with -- Q4_0 selector codebooks, the engine's fastest path) --
# drafting_fetch.ensure_tuned fetches it with the feed's signature and its own pinned
# size + SHA-256, into <ORCA_DIR>/dflash2/, the folder the engine's pack_path looks in.
# The Orca GGUF passes Strata's file-fit check (same architecture, hidden and vocabulary as
# the original -- it is the same model, only quantized), so the tuned pack is read for it
# too; the target verifies every draft, so a base-model drafter on an abliterated target
# stays lossless. Fallback: the old path
# -- download the pinned safetensors (incoai/Qwen3.8-Flash-Next-DFlash2), pack with
# dflash2_pack --q4_0, convert the selector (a minute of CPU, the same result).
# The MTP is not offered here: the Orca pack carries no draft layer, and the original's
# head is a separate 5 GB fetch -- dflash2 or none, as the recipe chose.
orca_drafter() {
  case "$STRATA_DRAFTING" in
    dflash2) ;;
    off) say "drafting off: the engine looks ahead in the text only (--spec)"; return 0 ;;
    *) say "!! STRATA_DRAFTING must be dflash2 or off for the Orca recipe"; return 1 ;;
  esac
  local py="$STRATA_DIR/terminal/.venv/bin/python"
  local data_root="$ORCA_DIR"
  local folder="$ORCA_DIR/dflash2"
  mkdir -p "$ORCA_DIR/packs/main" "$folder"
  # 1. Strata's tuned pack from the signed feed (no token, no conversion, the measured bytes)
  if [ -x "$py" ] && ( cd "$STRATA_DIR/terminal" && "$py" - "$data_root" <<'PY'
import pathlib, sys
sys.path.insert(0, ".")
from strata_control import drafting, drafting_fetch
data_root = pathlib.Path(sys.argv[1])
got = drafting_fetch.ensure_tuned(data_root, backend="cuda")
if got is None or not drafting.tuned_ok(data_root):
    sys.exit(1)
drafting.provide_vocab(data_root)
print("tuned pack ready: %s (%.0f MiB)" % (got.name, got.stat().st_size / 2**20))
PY
  ); then
    say "drafter: Strata's tuned DFlash2 pack (signed feed, selq4)"
    echo "tuned-$ORCA_DF2_REVISION" > "$folder/.collabosm-revision"
    return 0
  fi
  say "no tuned pack from the feed: packing the drafter from the pinned safetensors"
  [ -x "$py" ] || { say "!! no Strata .venv: the checkout step did not finish"; return 1; }
  local base="https://huggingface.co/$ORCA_DF2_REPO/resolve/$ORCA_DF2_REVISION"
  mkdir -p "$folder/src"
  local want="$ORCA_DF2_REPO@$ORCA_DF2_REVISION drafting=$STRATA_DRAFTING"
  if [ "$(cat "$folder/.collabosm-revision" 2>/dev/null)" = "$want" ] \
     && { [ -s "$folder/qwen3.8-flash-next-dflash2.q4_0.pack" ] || [ -s "$folder/qwen3.8-flash-next-dflash2.q4_0-selq4.pack" ]; }; then
    say "drafter already present: $want"
    return 0
  fi
  say "drafter: $ORCA_DF2_REPO @ ${ORCA_DF2_REVISION:0:12} (pinned size + SHA-256, packed with Strata's tool)"
  HF_TOKEN= "$py" - "$folder" "$base" "$ORCA_DF2_SIZE" "$ORCA_DF2_SHA256" <<'PY' || { say "!! the drafter download failed"; return 1; }
import hashlib, pathlib, sys, urllib.request
folder, base, size, sha = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
dst = pathlib.Path(folder) / "src" / "model.safetensors"
part = dst.with_suffix(".part")
def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
if dst.is_file() and dst.stat().st_size == size and digest(dst) == sha:
    print("  safetensors already here, verified")
else:
    resume = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(base + "/model.safetensors")
    if resume:
        req.add_header("Range", "bytes=%d-" % resume)
    with urllib.request.urlopen(req, timeout=120) as r:
        if r.status == 206:
            mode = "ab"
        elif resume:
            mode = "wb"; resume = 0
        else:
            mode = "wb"
        with open(part, mode) as out:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
    part.replace(dst)
    if digest(dst) != sha or dst.stat().st_size != size:
        sys.exit("the drafter's bytes are not the pinned ones")
    print("  safetensors fetched, verified")
PY
  [ $? -eq 0 ] || return 1
  # config.json is 1.2 KB and part of the same pinned revision
  HF_TOKEN= "$py" - "$folder/src/config.json" "$base/config.json" <<'PY' || { say "!! the drafter's config.json could not be fetched"; return 1; }
import pathlib, sys, urllib.request
dst, url = pathlib.Path(sys.argv[1]), sys.argv[2]
if not dst.is_file() or dst.stat().st_size != 1236:
    urllib.request.urlretrieve(url, dst)
PY
  local q4="$folder/qwen3.8-flash-next-dflash2.q4_0.pack"
  if [ ! -s "$q4" ]; then
    say "packing the drafter for the engine (numpy only, a minute)"
    ( cd "$STRATA_DIR/terminal" && "$py" tools/dflash2_pack.py "$folder/src/model.safetensors" \
        "$folder/src/config.json" "$q4.tmp" --q4_0 && mv "$q4.tmp" "$q4" ) || { say "!! dflash2_pack failed"; return 1; }
    # the pack is the engine's runtime file: its size and SHA-256 are the ones the
    # recipe pins (Strata pins the same bytes); anything else is deleted, not served
    local got
    got=$(wc -c < "$q4")
    if [ "$got" != "522458112" ]; then
      say "!! the packed drafter is $got bytes, not the pinned 522458112"; rm -f "$q4"; return 1
    fi
  fi
  # the Q4_0-selector conversion, Strata's own function (no network; a second or two):
  # the engine's "selector codebooks: Q4_0 rows" path, 174 MiB less VRAM. Its vocab
  # step reads Strata's shipped data/draft_vocab.bin beside the checkout -- no network.
  ( cd "$STRATA_DIR/terminal" && "$py" - "$folder" <<'PY'
import pathlib, sys
sys.path.insert(0, ".")
from strata_control import drafting, drafting_fetch
folder = pathlib.Path(sys.argv[1])
try:
    if drafting.engine_has_selector_q4() and not drafting.converted_ok(folder):
        drafting_fetch.convert_selector(folder)
    drafting.provide_vocab(folder)
except Exception as exc:                       # noqa: BLE001: the stock pack is a fine fallback
    print("selector conversion skipped: %r" % exc)
PY
  ) || say "  (the selector conversion did not run; the stock pack serves)"
  echo "$want" > "$folder/.collabosm-revision"
  say "drafter ready: $q4"
}

# The run config: docs/ORCA.md's shape, with collabosm's exact-routing pins. The engine reads the
# experts and the PLE table from the GGUF itself; --ple-io mmap maps the table through the OS page
# cache (Colab's overlay loop device caches its backing file; a second copy would push itself
# out), and STRATA_ROUTE_TAIL_SKIP=0 + STRATA_PREFILL_CPU_SHARE=0 keep every routed expert
# computed -- the answers the model would give, not the cached-subset approximation.
strata_orca_write_config() {
  local py="$STRATA_DIR/terminal/.venv/bin/python"
  local first
  first=$(ls "$ORCA_DIR"/models/*-"$ORCA_QUANT"-00001-of-*.gguf 2>/dev/null | head -1)
  [ -n "$first" ] || { say "!! no $ORCA_QUANT shard 1: cannot write the run config"; return 1; }
  local vision="${STRATA_VISION:-none}"
  local mmproj=""
  [ "$vision" = "none" ] || [ -z "${ORCA_MMPROJ_FILE:-}" ] || mmproj="$ORCA_DIR/models/$ORCA_MMPROJ_FILE"
  ORCA_CONFIG="$ORCA_DIR/strata-orca.json"
  # the engine flag names are the engine's own vocabulary (generate.cpp reads
  # --max-context, --mmap-experts, --resident-budget-gib, --kv-resident, --rope-scaling);
  # setup's CLI spells the context --context, the config is the engine's
  "$py" - "$STRATA_DIR" "$ORCA_CONFIG" "$ORCA_DIR/packs/main" "$first" "${STRATA_CONTEXT:?}" "${STRATA_KV:-k8v4}" \
      "$STRATA_DRAFTING" "$ORCA_DIR" "$mmproj" "$PORT" "$MODEL_ID" \
      "${STRATA_RESIDENT_BUDGET_GIB:-}" "$STRATA_PLE_IO" \
      "${STRATA_KV_RESIDENT:-}" "${STRATA_ROPE_SCALING:-}" "${STRATA_ROPE_SCALE:-}" \
      "${STRATA_YARN_ORIG_CTX:-262144}" "${STRATA_KV_PREFETCH:-1}" \
      "${STRATA_QSA_ROWS:-1}" "${STRATA_BF16_TC:-}" "${STRATA_VISION:-cpu}" <<'PY' || { say "!! could not write the run config"; return 1; }
import json, pathlib, sys
(root, cfg_path, pack, first, ctx, kv, drafting, df2dir, mmproj, port, model,
 budget, ple_io, kv_res, rope_scaling, rope_scale, yarn_orig,
 kv_prefetch, qsa_rows, bf16_tc, vision_mode) = sys.argv[1:]
ctx_int = int(ctx)
orig_int = int(yarn_orig or 262144)
args = ["--pack", pack, "--native", first, "--ple-gguf", first,
        "--expert-profile", str(pathlib.Path(root) / "terminal" / "data" / "expert-profile.bin"), "--expert-cache", "auto",
        "--ple-io", ple_io, "--prefill", "512", "--kv", kv, "--max-context", str(ctx_int)]
if kv_res and int(kv_res) > 0:
    args += ["--kv-resident", str(int(kv_res))]
# Automatic YaRN whenever context exceeds the model's native 262,144 window
if rope_scaling in ("yarn", "linear"):
    scale = rope_scale or ("%.6g" % max(1.0, ctx_int / float(orig_int)))
    args += ["--rope-scaling", rope_scaling, "--rope-scale", str(scale)]
    if rope_scaling == "yarn":
        args += ["--yarn-orig-ctx", str(orig_int)]
elif not rope_scaling and ctx_int > orig_int:
    scale = rope_scale or ("%.6g" % (ctx_int / float(orig_int)))
    args += ["--rope-scaling", "yarn", "--rope-scale", str(scale), "--yarn-orig-ctx", str(orig_int)]
if budget:
    args += ["--mmap-experts", "--resident-budget-gib", budget]
if drafting == "dflash2":
    # the engine's own choice among the packs here (tuned > converted > stock): Strata's rule
    sys.path.insert(0, str(pathlib.Path(root) / "terminal"))
    engine = str(pathlib.Path(root) / "engine" / "strata")
    engine_dir = pathlib.Path(root) / "engine"
    if (engine_dir / "libcudart.so.12").is_file() or (engine_dir / "libcublas.so.12").is_file():
        import os
        cur_ld = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = f"{engine_dir}:{cur_ld}" if cur_ld else str(engine_dir)
    pack_file = ""
    try:
        from strata_control import drafting as dm
        cand = dm.pack_path(df2dir, engine=engine, model_name="qwen3.8-flash-next-iq3_s", backend="cuda")
        if pathlib.Path(cand).is_file():
            pack_file = str(cand)
    except Exception:
        pass
    if not pack_file:
        packs = sorted(pathlib.Path(df2dir).rglob("*.pack"))
        pack_file = str(packs[0]) if packs else str(pathlib.Path(df2dir) / "dflash2" / "qwen3.8-flash-next-dflash2.q4_0.pack")
    args += ["--draft", "dflash2", "--draft-model", pack_file, "--draft-fallback", "none",
             "--spec", "6", "--draft-conf", "0.35"]
else:
    args += ["--spec", "4", "--spec-min-p", "0.5"]
# the engine binary: a ready-made feed engine is installed as a signed component, and the
# server resolves "component:strata-engine" against STRATA_COMPONENTS_DIR (the checkout's
# components folder) -- the same start path the desktop app uses, which also loads the
# package's own libraries and finds the picture reader inside it. A source build keeps
# the plain path. The vision reader follows the same rule: a reference when the feed's
# package ships strata-vision, the checkout's built one otherwise.
components = pathlib.Path(root) / "components"
feed_engine = (pathlib.Path(root) / "engine" / "BUILD.json")
try:
    use_component = json.loads(feed_engine.read_text(encoding="utf-8")).get("source") == "prebuilt" \
        and any((components / "engine").glob("*/engine-component.json"))
except (OSError, ValueError):
    use_component = False
exe = "component:strata-engine" if use_component else str(pathlib.Path(root) / "engine" / "strata")
env_cfg = {"STRATA_ROUTE_TAIL_SKIP": "0", "STRATA_PREFILL_CPU_SHARE": "0"}
if kv_prefetch == "1" and kv_res and int(kv_res) > 0:
    env_cfg["STRATA_KV_PREFETCH"] = "1"
if qsa_rows == "1":
    env_cfg["STRATA_QSA_ROWS"] = "1"
if bf16_tc in ("0", "1"):
    env_cfg["STRATA_BF16_TC"] = bf16_tc
cfg = {
    "exe": exe,
    "backend": "cuda",
    "args": args,
    "cwd": str(pathlib.Path(root) / "terminal"),
    "tokenizer": pack + "/tokenizer",
    "model_name": model,
    "log": str(pathlib.Path(cfg_path).with_suffix(".log")),
    "host": "127.0.0.1",
    "port": int(port),
    "env": env_cfg,
}
engine_dir = pathlib.Path(root) / "engine"
if (engine_dir / "libcublas.so.12").is_file() or (engine_dir / "libcudart.so.12").is_file():
    cfg["lib_dirs"] = [str(engine_dir)]
if drafting == "dflash2":
    cfg["drafting"] = "dflash2"
    cfg["model_name"] = "qwen3.8-flash-next-iq3_s"
    if model and model != cfg["model_name"]:
        cfg["aliases"] = [model]
if mmproj and pathlib.Path(mmproj).is_file():
    vision_exe = str(pathlib.Path(root) / "engine" / "strata-vision")
    if use_component and any((p / "strata-vision").is_file() for p in components.glob("engine/*")):
        vision_exe = "component:strata-vision"          # the reader of the package in use
    use_gpu_vision = (vision_mode == "gpu")
    cfg["vision"] = {"gpu": use_gpu_vision, "mmproj": mmproj, "model": first, "exe": vision_exe}
    if use_gpu_vision:
        cfg["vision"]["elastic"] = True
pathlib.Path(cfg_path).write_text(json.dumps(cfg, indent=1))
print("config args:", " ".join(args))
PY
  [ -f "$ORCA_CONFIG" ] || { say "!! could not write the run config"; return 1; }
  say "run config: $ORCA_CONFIG"
}

strata_orca_install() {
  status "stage=runtime"
  case "${STRATA_CUDA}" in auto|12|13) ;; *) say "!! STRATA_CUDA must be auto, 12 or 13"; return 1 ;; esac
  case "${STRATA_DRAFTING}" in dflash2|off) ;; *) say "!! STRATA_DRAFTING must be dflash2 or off"; return 1 ;; esac
  case "${STRATA_PLE_IO}" in mmap|direct|ram) ;; *) say "!! STRATA_PLE_IO must be mmap, direct or ram"; return 1 ;; esac
  case "${STRATA_BUILD:-1}" in 0|1) ;; *) say "!! STRATA_BUILD must be 0 or 1"; return 1 ;; esac
  # (the toolchain is checked where a compile happens, step 5: a ready-made engine
  # needs no g++ and no nvcc, and Colab's image has neither in the boot path)
  mkdir -p "$ORCA_DIR"

  # 1. the gated weights, before anything expensive
  status "stage=weights"
  orca_weights || return 1

  # 2. the checkout at the pinned commit
  if [ "$(git -C "$STRATA_DIR" rev-parse HEAD 2>/dev/null)" != "$STRATA_COMMIT" ]; then
    [ -d "$STRATA_DIR/.git" ] || git init -q "$STRATA_DIR"
    git -C "$STRATA_DIR" fetch -q --depth 1 "$STRATA_REPO" "$STRATA_COMMIT" \
      && git -C "$STRATA_DIR" checkout -q -f FETCH_HEAD || { say "!! could not fetch Strata $STRATA_COMMIT"; return 1; }
  fi

  # 3. Strata's venv (Colab's python has no ensurepip; setup.sh would reach for sudo apt)
  local venv="$STRATA_DIR/terminal/.venv"
  if ! "$venv/bin/python" -m pip --version >/dev/null 2>&1; then
    rm -rf "$venv"
    python3 -m venv "$venv" >/dev/null 2>&1 || {
      rm -rf "$venv"
      say "no ensurepip in $(python3 --version 2>&1): the .venv gets pip from get-pip.py"
      python3 -m venv --without-pip "$venv" \
        && curl -fsSL https://bootstrap.pypa.io/get-pip.py | "$venv/bin/python" - -q
    } || { say "!! could not make Strata's Python environment"; return 1; }
  fi
  say "Python for Strata: $("$venv/bin/python" --version 2>&1), $("$venv/bin/python" -m pip --version 2>&1 | cut -d' ' -f1-2)"
  local req_stamp="$venv/.collabosm-reqs"
  if [ "$(cat "$req_stamp" 2>/dev/null)" != "$STRATA_COMMIT" ] || ! "$venv/bin/python" -c "import numpy, jinja2, psutil, PIL, regex, tqdm, yaml" >/dev/null 2>&1; then
    say "installing Strata Python runtime dependencies into $venv"
    "$venv/bin/python" -m pip install -q -r "$STRATA_DIR/terminal/requirements.txt" \
      || { say "!! pip install -r terminal/requirements.txt failed"; return 1; }
    echo "$STRATA_COMMIT" > "$req_stamp"
  fi

  # 4. the drafter, then the pack. The drafter's tuned-pack path reaches into
  # <data_dir>/dflash2, and data_dir is read off --pack <data>/pack, so the pack folder
  # must exist (an empty one is fine: iq_pack fills it) before the drafter step runs.
  status "stage=weights"
  orca_drafter || return 1
  orca_pack || return 1

  # 5. the engine. STRATA_ENGINE_SOURCE=feed (the default): the ready-made package from
  # Strata's signed update feed -- download + verify + smoke test, no compile. Anything
  # else, or a feed that cannot serve this card: setup.sh --build compiles it (its own
  # stamp skips a finished build; --gpu 0 names the one card so no question waits). The
  # build also writes a qwen-menu run config beside the checkout: ours (step 6) is the
  # one serve.sh starts; the setup one is never used.
  status "stage=runtime"
  local -a vision_args=(--vision no)
  [ "${STRATA_VISION:-none}" = "none" ] || vision_args=(--vision cpu)
  local engine_ok=0
  if [ "$STRATA_ENGINE_SOURCE" = release ]; then
    if strata_release_engine_ready; then
      say "collabosm release engine already present: $("$STRATA_DIR/engine/strata" --version 2>&1 | tail -1)"
      engine_ok=1
    elif strata_release_engine_install; then
      if [ -f "$STRATA_DIR/engine/libcublas.so.12" ] && [ -f "$STRATA_DIR/engine/libcudart.so.12" ]; then
        say "bundled CUDA 12.9 runtime libraries present in $STRATA_DIR/engine"
        engine_ok=1
      elif strata_feed_engine_libs; then
        engine_ok=1
      fi
    else
      say "no collabosm release bundle available yet; trying Strata signed feed"
    fi
  fi
  if [ "$engine_ok" != 1 ] && { [ "$STRATA_ENGINE_SOURCE" = feed ] || [ "$STRATA_ENGINE_SOURCE" = release ]; }; then
    if strata_feed_engine_ready; then
      say "feed engine already present: $("$STRATA_DIR/engine/strata" --version 2>&1 | tail -1)"
      engine_ok=1
    elif strata_feed_engine_install && strata_feed_engine_libs; then
      engine_ok=1
    else
      say "no ready-made engine for this card; falling back to the source build"
    fi
  fi
  if [ "$engine_ok" != 1 ]; then
    # the fallback: a compile in this box. It needs a toolchain the image must already
    # have (Colab ships neither; this is the path for a card the feed has no package for).
    [ "${STRATA_BUILD:-1}" = "1" ] || {
      say "!! no ready-made engine for this card and STRATA_BUILD=0: nothing to serve"; return 1; }
    command -v g++ >/dev/null 2>&1 || { say "!! source-build needs g++ already installed (will not apt-install build tools)"; return 1; }
    strata_build_preflight || return 1        # from strata.sh: a driver-compatible nvcc, or refuse
    ( cd "$STRATA_DIR" && STRATA_CUDA="${STRATA_CUDA}" bash setup.sh --family qwen \
        --model IQ3_XXS --gguf-dir "$ORCA_DIR/models" "${vision_args[@]}" \
        --context 4096 --gpu 0 --build --yes --no-start ) \
      || { say "!! Strata setup --build failed (see the lines above)"; return 1; }
    [ -x "$STRATA_DIR/engine/strata" ] || { say "!! setup built no engine"; return 1; }
  fi

  # 6. the run config, last: it names the pack, the drafter and the engine this box has
  strata_orca_write_config || return 1
  say "Orca recipe ready: $ORCA_QUANT packed, drafting=$STRATA_DRAFTING, context ${STRATA_CONTEXT:-?}, kv ${STRATA_KV:-int8}, budget ${STRATA_RESIDENT_BUDGET_GIB:-full arena}"
}

strata_orca_start() {
  local cfg="${ORCA_CONFIG:-$ORCA_DIR/strata-orca.json}"
  [ -f "$cfg" ] || { say "!! no Orca run config: did bootstrap.sh run?"; return 1; }
  say "Strata-Orca server: $(basename "$cfg"), 127.0.0.1:$PORT"
  # STRATA_COMPONENTS_DIR: where a "component:strata-engine" / "component:strata-vision"
  # resolves to (the feed engine's store; harmless when the config names plain paths).
  ( cd "$STRATA_DIR/terminal" && STRATA_API_KEY="$KEY" STRATA_COMPONENTS_DIR="$STRATA_DIR/components" \
      exec nohup .venv/bin/python -u serve/server.py \
      --engine strata --config "$cfg" --port "$PORT" ) > "$LOG" 2>&1 &
}

STRATA_ORCA_PROC='serve/server.py --engine strata'

# The PLE table (in shard 1 of the Orca GGUF, read as a few rows per token) lives on Colab's
# overlay-backed disk: keep it in the page cache after every engine start, the loop strata.sh
# runs for the GSQ recipe. With --ple-io mmap the table is mapped, so a buffered pass warms it;
# the loop fires once a new engine has logged "session is up" (experts read, GPU cache filled).
strata_orca_warm() {
  local table log cfg
  table=$(ls "$ORCA_DIR"/models/*-"$ORCA_QUANT"-00001-of-*.gguf 2>/dev/null | head -1)
  [ -n "$table" ] || { say "no PLE shard 1 to warm under $ORCA_DIR/models"; return 0; }
  cfg="${ORCA_CONFIG:-$ORCA_DIR/strata-orca.json}"
  log=$("$STRATA_DIR/terminal/.venv/bin/python" -c "import json,sys; print(json.load(open(sys.argv[1]))['log'])" "$cfg" 2>/dev/null)
  [ -n "$log" ] || { say "no engine log in $cfg: the PLE table stays on disk"; return 0; }
  pkill -f 'strata_war[m]_loop' 2>/dev/null || true
  setsid nohup bash -c '
    strata_warm_loop() {
      local last="" seen=0 pid up t0
      while :; do
        pid=$(pgrep -f "/engine/strat[a] --serve" | head -1)
        up=$(grep -c "session is up" "$2" 2>/dev/null)
        [ "${up:-0}" -lt "$seen" ] && seen=0          # a new log
        if [ -n "$pid" ] && [ "$pid" != "$last" ] && [ "${up:-0}" -gt "$seen" ]; then
          t0=$(date +%s)
          dd if="$1" of=/dev/null bs=16M status=none
          echo "[warm $(date -u +%H:%M:%S)] PLE shard in the page cache in $(( $(date +%s) - t0 ))s (engine $pid)"
          last=$pid seen=${up:-0}
        fi
        sleep 20
      done
    }
    strata_warm_loop "$1" "$2"' strata-warm "$table" "$log" >> /content/strata-warm.log 2>&1 < /dev/null &
  say "PLE table: kept in the page cache after each engine start (/content/strata-warm.log)"
}
