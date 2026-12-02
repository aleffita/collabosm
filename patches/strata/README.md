# Custom Strata Patch Series (`patches/strata/`)

All custom engine patches applied on top of the pinned upstream `Niko1221/Strata`
commit live in this directory and are declared in order inside `runtime.toml`.

## Patch Governance Rules

1. **Format:** Export patches via `git format-patch --no-signature` using sequential
   numeric prefixes (`0001-short-kebab-title.patch`, `0002-...patch`).
2. **Registration:** Every active patch MUST be listed under `patches = [...]` in
   `runtime.toml` (unlisted `.patch` files fail `collabosm build check-patches`).
3. **Verification:** Every PR runs `uv run collabosm build check-patches`. Before
   merging a patch PR, run `uv run collabosm build check-patches --online` (or
   dispatch `build-runtime.yml`) to verify clean application and CUDA compilation
   against `sm_75`, `sm_80`, and `sm_89`.
4. **Provenance:** `build-runtime.yml` hashes every applied patch into
   `runtime-manifest.json` inside the published tarball and emits SLSA build
   provenance attestation on GitHub Releases.

## Planned Custom Patch Queue

- `0001-qsa-indexer-int8-vram.patch`: Quantize QSA `idx_pooled` from FP32 (6.0 GiB
  at 1M context) to INT8/FP8 (1.5 GiB), freeing ~4.5 GiB VRAM on T4/L4 for MoE experts.
- `0002-qsa-ssd-kv-tier.patch`: Wire Strata's 3-tier SSD KV backing (`O_DIRECT` +
  `overlayfs` fallback) into Qwen3.8-Flash-Next QSA streaming.
