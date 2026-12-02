## Summary

- What changed and why?

## GitFlow Target

- [ ] `feature/*` or `patch/*` -> `develop`
- [ ] `release/*` or `hotfix/*` -> `master` (remember back-merge into `develop`)

## Verification Checklist

- [ ] `uv sync --frozen`
- [ ] `uv run ruff check`
- [ ] `uv run pytest -v`
- [ ] `uv run collabosm recipes check`
- [ ] `uv run collabosm build check-patches`
- [ ] If touching `patches/` or `runtime.toml`: dispatched `build-runtime.yml` CUDA compile check
- [ ] No API keys, HF tokens, or billing side effects leaked
