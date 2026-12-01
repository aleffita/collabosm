# Open items

Small, living list of work that is designed but not built. Everything about the engine and the
drafter is **done** and lives in [DEVELOPER.md](DEVELOPER.md#orcarouter-recipes-the-gated-uncensored-pack):
the OrcaRouter recipes take Strata's ready-made engine from its signed update feed and Strata's own
tuned DFlash2 pack from the same feed, so nothing is compiled on the box.

## Dropped: the prep pipeline

An earlier design ([the old PREP-PIPELINE.md, removed]) had a prep job publish a pre-packed model
plus a prebuilt engine to a Hugging Face artifact repository, with Kaggle as a build host. **It is
not needed and will not be built.** The reasons it existed are gone:

- the engine is no longer compiled on the box (the signed feed's package covers every card the
  recipes target: `sm_80` gets the CUDA 12 build, `sm_75`/`sm_89` the CUDA 13 one);
- the drafter is no longer packed on the box (Strata's tuned Q4_0-selector pack is a 324 MiB
  download, not a 1.2 GB safetensors conversion);
- the `--compat-bf16` pack is a few minutes of CPU and its inputs (the 85.2 GB GGUF) have to be
  downloaded anyway, so publishing the pack would not remove a download.

No artifact repository, no dataset upload, no Kaggle account is involved in a start.

## 1. The thinking-effort selector vanishes in the harness

**Symptom:** the model thinks, but the harness offers no effort selector.

**What was measured** on a live A100 box: `/v1/models` answers a bare row — `{id, object, created,
owned_by}`, no capability fields — while a request with `reasoning_effort: "low"` comes back with a
non-empty `message.reasoning_content`. The template accepts `reasoning_effort`
(`xhigh | medium | low`) and `enable_thinking`, and `scripts/api_server.py` already forwards all
three wire shapes (flat, `chat_template_kwargs.*`, and the Responses-style `reasoning.effort`). So
the selector is missing because **nothing tells the client it can**. (The orchestrator detects
models through a discovery routine that reads capability fields out of the `/v1/models` row.)

**Fix:** enrich the `/v1/models` row, in the layer that owns the row.

| server | today | fix |
|---|---|---|
| `scripts/api_server.py` (exl3) | bare row | add `supported_parameters: ["reasoning_effort", …]` and the ladder, from what the code already knows |
| Strata `serve/server.py` (strata, strata-orca) | rich row (context, `limit`, `architecture`), but no reasoning fields | do not patch upstream: enrich in the collabosm proxy, which already rewrites `/v1/*`. A recipe-declared capability block (`MODEL_CAPS`-style) keeps it honest per model |
| Maya `maya.py` | unknown | same proxy-side treatment if ever needed |

**Open question before implementing:** the exact field set the installed orchestrator reads
(`supported_parameters` + `supported_reasoning_levels`/`default_effort`, versus the object shape
`reasoning: {supported_efforts, default_effort, mandatory}`). Confirm against the installed
discovery code first; then advertise exactly the levels the model's template honors — for the exl3
pack, `["low", "medium", "xhigh"]` and nothing more, since its thinking is template-driven and
shares `max_tokens` with the answer. The Orca pack's own template is the source of truth for its set
(`tokenizer/chat_template.jinja` in the pack).

## 2. Per-key limits and rate limiting

Strata's server has this natively (`server.py`, `KeyLimits`): a run config's
`"api_keys": {"<key>": {"name": …, "max_concurrent": N, "reserved_capacity": R}}`, plus
comma-separated keys in `"api_key"`. Over-limit requests wait (bounded by `queue_timeout`, then the
same 429 as the engine queue); `reserved_capacity` pins slots of a `--parallel` server for one key;
`GET /status` shows names, in-flight counts and limits and never the keys; a malformed entry
refuses the start.

**Design:** the box keeps its single internal key (the tunnel secret, unchanged) and the local
proxy stays the identity boundary — it already accepts any local key and substitutes the real one.
The dashboard mints named local keys (`~/.collabosm/keys.json`, hashes only) that map to `api_keys`
entries for Strata engines, or to proxy-side admission for the exl3 server (which would need the
same counting in `api_server.py`). The rail then mirrors `api_keys` from `/status` per key.

## 3. Image generation (out of scope)

Image *understanding* is wired: the Orca repo's F16 `mmproj` plus Strata's CPU `strata-vision`
reader, named in the run config as `component:strata-vision`. Image *generation*
(`POST /v1/images/generations`) is a different model and, if ever wanted, a separate recipe — not a
tower added to this one.
