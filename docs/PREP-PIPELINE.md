# Prep-once, boot-fast: the prebuilt-artifact pipeline (design — NOT implemented)

Status: **design only, nothing implemented.** The current Orca path (`engine: strata-orca`,
`scripts/strata-orca.sh`) stays as built and documented in DEVELOPER.md; this document is the
plan to make its cold boot cheap. Decisions to make are at the end.

Date of analysis: 2026-11-30. Everything cited here was verified against Strata tag `v0.2.23`
(commit `3cc9d598dcf98b7e7efd3cc706d818c97fceb292`) and the live collabosm code.

## 1. The problem, in numbers

A first Orca start on a fresh Colab box pays, every single session (the box's disk is wiped
between sessions):

| step | cost today | why it recurs |
|---|---|---|
| gated GGUF download (85.2 GB) | ~4–8 min | weights are not published in a ready-to-run form |
| `iq_pack.py --compat-bf16` | ~2–5 min | the pack is built on the box |
| DFlash2 fetch + `dflash2_pack.py` | ~2 min | the drafter pack is built on the box |
| **Strata source build (`setup.sh --build`)** | **~15–25 min** | the engine binary is compiled on the box |
| first load (arena, PLE warm) | ~5–10 min | unavoidable |

The build is pure waste — it produces the same bytes on every A100 — and the pack is waste too:
the `--compat-bf16` pack of a pinned GGUF revision is a deterministic function of that revision.
Both belong in a **published prep artifact**, not in the billed path.

## 2. What the prep job publishes (the artifact)

One Hugging Face repository, e.g. `fitalabs/qwen38-fn-orca-strata-prep` (the `fitalabs` org is
on your `hf auth whoami`; it holds no repos yet). Contents:

```
prep-v1/
  pack/                      # tools/iq_pack.py --gguf <shard1> --compat-bf16 output
    index.txt  native_experts.txt  dense.bin  extra.bin*  compat-bf16.json
    tokenizer/               # exported from the GGUF, with the chat template
    (.done markers per upstream convention)
  dflash2/
    qwen3.8-flash-next-dflash2.q4_0.pack            # 522,458,112 B (Strata's pin)
    qwen3.8-flash-next-dflash2.q4_0-selq4.pack      # 339,694,592 B (converted selector)
    draft_vocab.bin
  engine/                    # ONLY if the release path below is taken (section 3.2)
    strata  strata-vision  libstrata_kq.so  BUILD.json
  collabosm-manifest.json    # everything pinned, so the VM can verify before it trusts
```

`collabosm-manifest.json` (the contract between the prep job and the boot):

```json
{
  "prep_version": 1,
  "engine_commit": "3cc9d598dcf98b7e7efd3cc706d818c97fceb292",
  "model_repo": "orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF",
  "model_revision": "98eb3357afd966c25cadd082c7f830eafde7aa52",
  "quant": "IQ3_XXS",
  "shards": {"00001-of-00002": {"bytes": 44637691008, "sha256": "..."},
              "00002-of-00002": {"bytes": 40564977024, "sha256": "..."}},
  "mmproj": "mmproj-Qwen3.8-Flash-Next-Uncensored-F16.gguf",
  "pack_sha256": {"index.txt": "...", "dense.bin": "...", "tokenizer/vocab.json": "..."},
  "dflash2": {"q4_0.pack": {"bytes": 522458112, "sha256": "cda40d62..."},
               "selq4.pack": {"bytes": 339694592, "sha256": "4a42b982..."}},
  "engine": {"cuda": 13, "sha256": "...", "built_from": "strata-v0.2.23 + patch x/y"},
  "vision": {"tower": "mmproj F16", "encoder": "strata-vision (cpu)"}
}
```

**What stays on the box's own download:** the two GGUF shards. They are *runtime inputs*
(`--native`, `--ple-gguf`), not build outputs — re-quantizing them would change the model, and
a prebuilt pack does **not** replace them: the engine reads experts and the PLE table from the
GGUF itself (`--native` + the index's native rows). The pack adds the converted dense
projections + tokenizer. So the cold-boot download is the same 85.2 GB either way; the *work*
around it (build + pack + drafter) drops to zero.

**Boot with the artifact:** `snapshot_download(prep repo, allow_patterns=...)` (public — no
token), `snapshot_download(orca GGUF, allow_patterns=shards+mmproj)` (gated — the session
token), write the run config, start. The billed prep shrinks to the download + first load:
**~11–16 min instead of ~30–45**, and it removes every compile-related failure mode from the
billed path.

## 3. Where the prep job runs, and where the engine binary comes from

Two constraints fight each other:

- the pack must be **byte-deterministic** (it is pure numpy; Strata's own docs state the pack
  bytes are identical across x86 Win/Linux/aarch64 for the *drafter* pack — the same holds for
  `iq_pack`'s outputs given the same numpy), and
- the **engine binary is not portable** — it is a CUDA build. Colab A100s are `sm_80`; Strata's
  ready-made engine packages are built for RTX-class archs and the release feed ships
  `linux-x86_64-cuda-cuda13` archives whose `BUILD.json` arch list must contain 80. The CUDA 12
  experimental package *does* carry sm_60–sm_80 code (that is why Pascal/Volta use it), so it
  runs on the A100; the CUDA 13 one's coverage of sm_80 must be checked before choosing.

### 3.1 The engine binary — three sources, in order of preference

1. **Strata's own release archive** (`strata-engine-<ver>-linux-x86_64-cuda-cuda13.tar.gz`, or
   the cuda12 variant), verified by the existing SHA-256-pinned path `strata.sh` already has
   (`STRATA_PREBUILT_URL` + `STRATA_SHA256`, `--prebuilt` into `setup.sh`). Zero compile
   anywhere, *if* the archive's BUILD.json arch list contains 80. **Action: probe the v0.2.23
   / current release archive's BUILD.json on an A100 box (cheap) — this decides everything.**
2. **A one-time, out-of-band compile** of the pinned commit (your own Linux machine with a CUDA
   12.8/13.0 toolkit, or a short paid Colab session), published into the prep repo under
   `engine/`. The manifest pins its SHA-256; the VM just downloads it. This is what the prep
   *job* does when option 1 doesn't fit.
3. **Compile on the box, once per session** — today's behavior, kept as the automatic fallback
   when the artifact is missing or its manifest mismatches the recipe's pins.

### 3.2 Where the job runs

| host | GPU for the build? | cost | verdict |
|---|---|---|---|
| **Colab (free T4 / paid A100)** | yes | CU quota; the build is ~20 min | works, but re-bills whenever the artifact is rebuilt; good for the *first* build (option 3.1.2) |
| **Kaggle (T4 ×2, ~30 h/week, internet on)** | T4 is `sm_75` — a CUDA 13 build targets sm_75+, **not** sm_80; a CUDA 12 build can emit `80;90` PTX for the A100 | ~free quota | fine for the pack/drafter (CPU-only steps); the engine build needs the right arch flags |
| **GitHub Actions** | no NVIDIA runners | free | deterministic pack/drafter steps only; engine build no |
| **your Mac (M3 Pro)** | no CUDA | free | pack + drafter + manifest yes (pure numpy/python); engine binary no |

**Recommended split:** the *deterministic, CPU-only* part (pack, drafter packs, manifest, the
`vision/` mmproj copy) is the artifact's core and can be built anywhere reproducible (a
GitHub Actions job or your Mac, pinned to Strata `v0.2.23` + numpy pins); the *engine binary*
is a separate, rarely-rebuilt companion fetched from release archives (3.1.1) or one paid
compile (3.1.2). One job per model-revision bump, not per session.

## 4. The vision tower — in scope, and it splits in two

The user wants the "vision tower". Two distinct things:

1. **Image understanding** (images in → text out): the `mmproj-Qwen3.8-Flash-Next-Uncensored-F16.gguf`
   (0.91 GB, present in the Orca repo) + the `strata-vision` CPU encoder (compiled from the
   llama.cpp fork inside Strata's `third_party/strata-llama`, pin `3cf03257`). The GSQ recipe
   already runs this end-to-end (the red/blue fixture check in MEASURED.md). The prep artifact
   should carry the mmproj and, if 3.1.2 compiles the engine, the `strata-vision` binary too.
   The run config gains the `vision` section (already supported by `serve/server.py`).
2. **Image generation** (text → images): Strata has it (`/v1/images/generations`,
   stable-diffusion.cpp, Qwen-Image-2.1-Turbo, `serve/images.py`) — but it is a *different
   model* (a diffusion tower), not the Flash-Next model's vision weights. Out of scope for the
   Orca recipe; worth a separate recipe later if you want it (it runs beside the text engine on
   the same GPU, sized for a 24 GB+ card; the A100-80G can host both).

## 5. The DSpark / drafter question, settled

Earlier analysis said "no DSpark exists for Flash-Next". Corrected, two ways:

- **Strata v0.2.23's default drafter for Qwen3.8-Flash-Next is DFlash2** (the block-diffusion
  drafter, `incoai/Qwen3.8-Flash-Next-DFlash2` @ `a22a1744`), and it is lossless (the target
  verifies every draft, so the abliterated fine-tune's answers are untouched). The Orca path
  already ships it.
- A **DSpark drafter trained for the Flash-Next base model does exist** as a community/first-party
  artifact for the *EXL3/other* stacks (`phruut/Qwen3.8-Flash-Next-mtp-ngram-vision-dflash2-exl3`
  and related). For Strata it is irrelevant (Strata standardized on DFlash2), and a drafter
  trained for the base model can be used with the abliterated variant for the same reason
  DFlash2 can: it drafts, the target verifies. If the base-model DSpark drafter is ever wanted
  for a *non-Strata* engine (e.g. an EXL3 recipe), it would ride the same prep-artifact
  pattern: publish the drafter pack next to the model pack.

## 6. The thinking-effort selector (the DSH /v1/models gap)

### 6.1 What was observed

- The live box (`a100-80g/qwen38-fn`) answers `/v1/models` with a bare row:
  `{id, object, created, owned_by}` — no capabilities at all.
- The model **does** think: a `reasoning_effort: "low"` request against the live template came
  back with a non-empty `message.reasoning_content`. The pack's chat template accepts
  `reasoning_effort` (`xhigh | medium | low`) and `enable_thinking`, and `api_server.py`
  already forwards all three wire shapes (flat `reasoning_effort`,
  `chat_template_kwargs.reasoning_effort`, Responses-style `reasoning.effort`).
- So the selector is missing **not because the model can't, but because nothing tells the
  client it can.**

### 6.2 The schema DSH's discovery reads

DSH's model discovery (the pi-adapter lineage) reads, per model row, the flat
`supported_parameters` list (llama.cpp's convention: `"reasoning_effort"` in that array
advertises the effort selector) and the ladder itself under
`supported_reasoning_levels: [{effort, ...}]` with an optional `default_effort`. Recent
discovery fixes (can1357/oh-my-pi#20879) additionally read the **object wire shape**:
`reasoning: {supported_efforts: [...], default_effort: "...", mandatory: false}`. The exact
field set depends on the DSH build — **open item: confirm against the installed DSH's
model-discovery code before implementing** (the dsh-doc skill locates the installed
documentation and package sources).

### 6.3 Where to fix it (three servers, one vocabulary)

| server | today | fix |
|---|---|---|
| `scripts/api_server.py` (exl3) | bare row | add a capabilities block to the `/v1/models` row, derived from what the code already knows: `reasoning_effort` in `supported_parameters`, the ladder `["low","medium","xhigh"]` (the template's three) in `supported_reasoning_levels`, `vision` from `VISION_WANTED/available`, context from `ROPE`, `max_tokens` default |
| Strata `serve/server.py` (both strata and strata-orca) | rich row, but **no reasoning fields** (verified: no `supported_*` anywhere in the package) | collabosm cannot patch the engine's server in-place — but the **collabosm frontend proxy is the natural place**: it already rewrites `/v1/*`. A small models-row enrichment in the proxy (or a `MODEL_CAPS` env the recipe sets) gives every engine the same advertised vocabulary without touching upstream. Upstream PR optional: the row already carries `architecture.input_modalities`, so adding `supported_parameters` there is a small, welcome change |
| Maya `maya.py` | unknown | same proxy-side treatment if ever needed |

The effort→template mapping is per-model: `low|medium|high|xhigh` wire names → the template's
`low|medium|xhigh` (drop `high`, or map it to `xhigh`; the api_server already normalizes).
The proxy must not *invent* a ladder for a model whose template ignores the field — hence the
manifest/`MODEL_CAPS` route: **the recipe declares what its model actually honors.**

### 6.4 Honest limits

- The exl3 pack's thinking is template-driven (no separate budget); the effort levels are the
  template's, and `max_tokens` is shared with reasoning. The row should advertise exactly
  `["low", "medium", "xhigh"]`, nothing more.
- Strata's server has its own `reasoning_effort` plumbing (`none|low|medium|high`) that the
  proxy can advertise as-is for Orca once the first GPU run confirms the Orca template's set.
- The Orca (abliterated) template may differ from the base pack's — the prep job should dump
  the template's accepted values (the `tokenizer/chat_template.jinja` in the pack is the
  source of truth) into the manifest, and the recipe's `MODEL_CAPS` derives from it.

## 7. The model-name / mux question (the other half of "model not detected")

A second, quieter bug in the same area: **the served id and the registry id disagree.**

- The recipe's `served_id` is `qwen3.8-flash-next-uncensored-iq3_xxs`, but the run config's
  `model_name` (what Strata's `/v1/models` reports as `id`) was set to `MODEL_ID` — and
  Strata's drafter table keys the *set* off `model_name` (`drafting.set_of`:
  `qwen3.8-flash-next-uncensored-iq3_xxs` is not a known set → "untested" treatment).
  docs/ORCA.md's own example names it `orcarouter-qwen3.8-flash-next-uncensored-iq3_xxs`.
- The exl3 api_server already supports a **mux id list**: `MODEL_IDS` env → `/v1/models`
  advertises several ids, and requests select by `model` field (checked against the list).
  Strata does the same with `svc.aliases` (`/v1/models/{id}` retrieve included).

Fix shape (design): the run config carries `model_name = orcarouter-qwen3.8-flash-next-uncensored-iq3_xxs`
(the set-shaped name Strata understands) and the collabosm layer advertises **both** ids —
the human-readable `served_id` as an alias. The frontend's coupling already reads
`/v1/models` ids and the rail maps them back to the recipe; making `live_model` accept an
alias keeps the ledger and the model card honest. No engine change needed for the exl3 path
(it already has `MODEL_IDS`); for Strata the alias rides in the config `model_name` +
the proxy's row enrichment.

## 8. API key / rate limiting (the "per-key" ask)

**Verified feature, not a guess:** Strata's server (0.2.x) has per-key admission limits —
`"api_keys": {"<key>": {"name": "...", "max_concurrent": N, "reserved_capacity": R}}` in the
run config, plus comma-separated multi-keys in `"api_key"` (`key_list`, #1344). Semantics
(`KeyLimits`, server.py):

- a request counts against its key from queue-entry to finish; over-limit requests **wait**
  (bounded by `queue_timeout`, then the same 429 the engine queue uses);
- `reserved_capacity` pins slots of a `--parallel` server for one key alone (no preemption —
  the reservation holds at the next admission);
- `GET /status` shows per-key names/inflight/limits, never the keys;
- a misconfigured entry **refuses the start** (named by entry index, never by key).

Design for collabosm: the box keeps its single internal key (the tunnel secret, unchanged);
the **frontend proxy is the identity boundary** — the local side already accepts any key and
substitutes the real one (`local_key`). The dashboard's control panel would let you mint
named local keys (`collabosm` generates them, stores hashes in `~/.collabosm/keys.json`) that
map to `api_keys` entries with `max_concurrent`/`reserved_capacity` when the engine is Strata
(or to proxy-side admission when it is the exl3 server, which would need the same counting
implemented in `api_server.py` — smaller, since it already queues on one conductor thread).
The rail's per-key view then mirrors `api_keys` from `/status`. This also gives a per-consumer
activity view for the dashboard.

## 9. The pipeline, end to end (target state)

```
[prep, off-box, per model-revision]
  CI job (or one paid compile + your Mac for the CPU steps):
    checkout strata v0.2.23 → iq_pack --compat-bf16 → dflash2 pack + selq4
    → collect engine binary (release archive, or the one-time compile)
    → dump template capabilities → build collabosm-manifest.json
    → upload to fitalabs/qwen38-fn-orca-strata-prep (public; gated shards stay upstream)

[cold boot, on the box, billed]
  1. restore/verify box
  2. upload kit + (gated) HF token file
  3. bootstrap: snapshot_download(prep, public) + snapshot_download(shards+mmproj, gated)
     verify against manifest; fall back to build-on-box if the manifest mismatches
  4. serve.sh: write run config from the prep paths + recipe env; start; warm PLE page cache
  → ready in ~11–16 min, no compile, no pack, no drafter fetch on the clock

[frontend, the dashboard phase]
  - /v1/models enrichment (capabilities + dual ids) at the proxy, per MODEL_CAPS
  - named local keys → engine api_keys / proxy admission; per-key panel from /status
  - config editor over the recipe env knobs (context/KV/drafter/budget) — phase 2
```

## 10. Risks and open items

1. **Engine binary portability** — probe the release archive's `BUILD.json` for `sm_80` on an
   A100; decides section 3.1.1 vs 3.1.2. (Cheap, one box session.)
2. **DSH's exact discovery schema** — confirm against the installed DSH (dsh-doc) before
   writing the row; the two candidate shapes above are from the pi lineage.
3. **Gated-terms surface area** — publishing the *pack* is safe (derived weights, same Apache-
   2.0 lineage as Orca's own redistribution of the abliterated weights); publishing the *shards*
   would not be, and we don't. Keep the prep repo pack-only + binaries.
4. **Determinism** — pin numpy/jinja2/regex versions in the prep job (Strata's own
   `requirements.txt` pins exist; reuse them) so the manifest hashes are reproducible.
5. **Token lifetime** — `provision.py` refuses a gated start without a login; the prep job
   needs one *with write scope* on `fitalabs` (a fine-grained token, separate from the login).
6. **Kaggle as a second boot host** — the idea of booting on Kaggle (free GPU, same
   `kaggle.json` auth) is a bigger fork: collabosm's whole control plane is the Colab CLI
   (restore/keepalive/tunnel/heartbeat). Worth its own design note; the prep artifact helps
   that path equally (it removes the build from *any* host's cold boot).

## 11. Suggested build order (when implementation resumes)

1. Probe the release archive's arch list on an A100 (one session, decides the engine source).
2. The prep job (GitHub Actions for the CPU part; the engine binary per section 3.1) → first
   `fitalabs/qwen38-fn-orca-strata-prep` publish, manifest v1.
3. `strata-orca.sh` gains `ORCA_PREP_REPO`/`ORCA_PREP_REVISION` env (recipe-level): artifact
   download + manifest verify, with today's build-on-box as the fallback branch.
4. Proxy-side `/v1/models` enrichment (capabilities + ids), `MODEL_CAPS` per recipe — after
   the DSH schema is confirmed against the installed build.
5. Named keys → `api_keys` (Strata) / proxy admission (exl3) — with the dashboard phase.
