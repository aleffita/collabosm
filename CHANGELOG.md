# Changelog

All notable changes to `collabosm` are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [v0.2.0] - 2026-12-01

### Features
- **cli:** introduce Typer CLI (`collabosm serve`, `up`, `down`, `sessions`, `balance`, `recipes`, `auth`, `shortcut`, `build`, `release`, `flow`) packaged via `pyproject.toml` and `uv`
- **control-plane:** redesign UI around a Control-Plane-First tabbed layout with composable 614K–1M Launch Studio, live VRAM/RAM/cost calculator, and lazy-mounted Chat WebUI
- **runtime:** add declarative `runtime.toml`, `patches/` governance, GitHub Actions CUDA 12.9 prebuilt runtime pipeline (`sm_75` T4, `sm_80` A100, `sm_89` L4) with SLSA provenance, and zero-build Colab release loader (`strata-release-engine.sh`)

### Refactoring
- **core:** replace legacy `frontend/` & `scripts/` monoliths with modular `src/collabosm/` package, FastAPI + Uvicorn + `httpx` async SSE gateway, and `google-colab-cli==0.7.4` managed directly by `uv`
- **tests:** remove all production `--mock` / `fake_provision.py` code and replace with `pytest` + `ruff` suite using clean dependency injection under `tests/`
