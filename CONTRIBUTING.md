# Contributing & Corporate GitFlow Policy

## Branching Model (GitFlow: `master` + `develop`)

- **`master`**: Production release branch. Only receives merges from `release/*` and `hotfix/*` via pull request. Every release is tagged with an annotated SemVer tag (`vX.Y.Z`). Kept named `master` to stay sync-compatible with `upstream/master`.
- **`develop`**: Active integration branch. All new features and custom engine patches branch from and merge back into `develop` via PR.
- **`feature/<slug>`**: New features or refactors (branched from `develop`, PR into `develop`).
- **`patch/<slug>`**: Custom runtime patches under `patches/` + `runtime.toml` updates (branched from `develop`, PR into `develop`, verified via `build-runtime.yml`).
- **`release/vX.Y.Z`**: Release preparation (branched from `develop`, PR into `master`, back-merged into `develop`, tagged on `master`).
- **`hotfix/<slug>`**: Urgent production fixes (branched from `master`, PR into `master`, back-merged into `develop`).

Use the built-in CLI to enforce these rules automatically:

```bash
uv run collabosm flow status
uv run collabosm flow start feature my-feature
uv run collabosm flow start patch qsa-int8-indexer
uv run collabosm flow finish --title "feat(control): add telemetry chart"
```

## Conventional Commits

PR titles and commit subjects follow Conventional Commits:
- `feat(scope): ...`
- `fix(scope): ...`
- `perf(scope): ...`
- `refactor(scope): ...`
- `build(scope): ...`
- `ci(scope): ...`
- `docs(scope): ...`
- `test(scope): ...`
- `chore(scope): ...`

## Custom Runtime Builds & Releases

1. Add patch files in `patches/strata/NNNN-name.patch` and register them in `runtime.toml`.
2. Verify locally:
   ```bash
   uv run ruff check
   uv run pytest
   uv run collabosm build check-patches --online
   ```
3. Dispatch a cloud CUDA 12.9 build (`sm_75`, `sm_80`, `sm_89`):
   ```bash
   uv run collabosm build runtime --target strata-colab-cuda12 --watch
   ```
4. Cut a SemVer release:
   ```bash
   uv run collabosm release prepare minor
   uv lock && uv run pytest
   git commit -am "chore(release): prepare v0.3.0"
   uv run collabosm flow finish --title "chore(release): v0.3.0"
   # After PR merges to master:
   git checkout master && git pull
   uv run collabosm release publish
   ```
