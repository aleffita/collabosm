#!/usr/bin/env bash
# strata-feed-engine.sh — the ready-made Strata engine, from Strata's signed update feed.
#
# The 0.2 releases publish no flat engine zip: the release page carries one package per
# card family (strata-engine-<ver>-linux-x86_64-cuda-cuda12.tar.gz and friends), listed by
# strata-feed.json — an Ed25519-signed feed, the same one `strata update` and the desktop
# app read. This file fetches the package for THIS card and installs it into the checkout,
# so a boot never pays for a compile: download + verify + a --version smoke test, minutes
# instead of tens of minutes.
#
# Everything the install does, it verifies, with Strata's own code from the checkout (its
# venv's Python, its vendored cryptography, its shipped update keys):
#   * the feed's signature, against the keys the checkout ships (update_keys.json);
#   * the archive's size and SHA-256, against the signed feed (transfer.download resumes);
#   * the manifest the feed names, the package's own signature, and every file's SHA-256
#     (engine_component.verify full) — the same checks `strata update` makes, plus the
#     package-vs-feed field agreement the docker fetcher makes;
#   * the package fits this card (feed.engine_fit_reasons: backend, archs, min driver);
#   * the binary runs: `strata --version` answers.
# Nothing here reaches for a mirror or an unsigned copy: the keys are the checkout's, the
# feed is the checkout's release feed, and a refusal says so and stops.
#
# The installed BUILD.json carries "source": "prebuilt", so setup.py's --build path stays
# untouched by a later fallback boot. The run config names the engine "component:strata-engine"
# and the picture reader "component:strata-vision", against STRATA_COMPONENTS_DIR set to
# <dir>/components — the server's own resolution: with_component_engine puts the package's
# folder first on the engine's LD_LIBRARY_PATH (package_lib_dirs), server.py resolves a
# vision "exe" reference through the same component folder, and with_current_reader
# re-points a reader path into the package in use. The reader ships beside the engine
# (package_engine.py).
#
# Variant rule (why this is not one URL): the feed's CUDA 13 build carries no sm_80 code —
# an A100 takes the CUDA 12 package (sm_75/80/86/89/120 cubins). The pick is by cubin
# coverage of this card, newest first, the newer-driver build winning between equal
# versions (feed.select_engine's own rule); STRATA_ENGINE_VARIANT pins a variant when set.
# Cubin coverage is deliberately stricter than feed.engine_fit_reasons: that one lets the
# cuda13 package pass on an sm_80 card through its compute_120 PTX entry — a JIT that
# cannot lower to sm_80 — and the version-first max would pick cuda13 for every card.

strata_feed_engine_ready() {         # a usable ready-made engine installed in $STRATA_DIR?
  local meta="$STRATA_DIR/engine/BUILD.json"
  [ -x "$STRATA_DIR/engine/strata" ] && [ -f "$meta" ] || return 1
  grep -q '"source": *"prebuilt"' "$meta" 2>/dev/null || return 1
  [ "$(cat "$STRATA_DIR/engine/.collabosm-commit" 2>/dev/null)" = "$STRATA_COMMIT" ] || return 1
  [ -n "$(ls -d "$STRATA_DIR"/components/engine/*/ 2>/dev/null | head -1)" ] || return 1
  "$STRATA_DIR/engine/strata" --version >/dev/null 2>&1
}

strata_feed_engine_install() {       # fetch + verify + install into $STRATA_DIR; needs its .venv
  local py="$STRATA_DIR/terminal/.venv/bin/python"
  [ -x "$py" ] || { say "!! no Strata .venv: the checkout step did not finish"; return 1; }
  command -v nvidia-smi >/dev/null 2>&1 || { say "!! feed engine needs nvidia-smi to pick the package"; return 1; }
  say "engine: the ready-made package from Strata's signed update feed"
  ( cd "$STRATA_DIR/terminal" && STRATA_ENGINE_VARIANT="${STRATA_ENGINE_VARIANT:-}" "$py" - "$STRATA_DIR" <<'PY'
"""Install the signed feed's engine package for this card into the checkout.

Stdlib + the checkout's own strata_control: the check chain of `strata update` and of
tools/docker/fetch-engines.py (its test-start is replaced by a --version smoke test —
this box serves the model, not the updater's sandbox). Prints what it picked; a refusal
exits non-zero with the reason, and the shell turns that into the source-build fallback.
"""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

sys.path.insert(0, ".")
from strata_control import engine_component as ec, feed as feedmod, signing, transfer, updater

root = Path(sys.argv[1])
eng, components = root / "engine", root / "components"


def cubin_covers(archs, card):
    """Native machine code for this card: an exact sm_XX match, or the same major with a
    lower minor (CUDA's cubin compatibility). PTX is no help on an OLDER card than its
    number, so unlike ec.arch_covers this does not let compute_120 stand in for sm_80."""
    return any(a.startswith("sm_") and (int(a[3:]) == card
               or (int(a[3:]) // 10 == card // 10 and int(a[3:]) % 10 <= card % 10))
               for a in archs)


def cuda_card():
    """The compute capability of the first NVIDIA card as a number (80); None when nothing
    answers — then the coverage check passes any cuda package, the same 'cannot tell' rule
    engine_fit_reasons uses, and the package's min_driver still has to pass."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
        if out and out[0].replace(".", "", 1).isdigit():
            major, _, minor = out[0].partition(".")
            return int(major) * 10 + int(minor or 0)
    except Exception:                                  # noqa: BLE001 - a probe, never a refusal
        pass
    return None


def detect_card():
    """The test hook: COLLABOSM_FAKE_CARD stands in for the probe (the unit test of the
    picker); otherwise the card answers, or None and the coverage check cannot tell."""
    fake = os.environ.get("COLLABOSM_FAKE_CARD", "").strip()
    if fake.isdigit():
        return int(fake)
    return cuda_card()


card = detect_card()
variant_wanted = os.environ.get("STRATA_ENGINE_VARIANT", "").strip().lower()

# 1. the signed feed, from the checkout's release feed, with the checkout's keys
trusted = signing.load_trusted_keys()
source = feedmod.DEFAULT_FEED
payload = transfer.read_small(source, timeout=30)
signature = transfer.read_small(source + ".sig", timeout=30)
feed = feedmod.verify_and_parse(payload, signature, source=source, trusted=trusted)

# 2. the package: linux-x86_64 cuda, this card covered, newest first; a named variant pins
hw = updater.detect_hardware()
candidates = [p for p in feed.engine
              if p.platform == "linux-x86_64" and p.backend == "cuda"
              and (not variant_wanted or p.variant.lower() == variant_wanted)]
if card is not None:
    candidates = [p for p in candidates if cubin_covers(p.archs, card)]
if not candidates:
    have = sorted({p.variant for p in feed.engine if p.platform == "linux-x86_64" and p.backend == "cuda"})
    sys.exit(f"the signed feed has no CUDA engine with code for sm_{card} (variants: {', '.join(have) or 'none'})")
def driver_key(p):
    # the same tie-break feed.select_engine and engine_component.resolve use between
    # equal versions: the build for the newer driver (cuda13 beside cuda12) wins
    v = str((p.min_driver or {}).get("nvidia") or "0")
    return tuple(int(x) for x in v.split(".") if x.isdigit()) or (0,)

pkg = max(candidates, key=lambda p: (feedmod.version_key(p.version), driver_key(p)))

# 3. the archive: size + SHA-256 against the signed feed (a .part left here resumes)
work = root / ".feed-work"
work.mkdir(exist_ok=True)
archive = work / (pkg.url.rsplit("/", 1)[-1] or pkg.build_id)
print(f"  fetching {pkg.label} ({pkg.size / 2**20:.0f} MiB, build {pkg.build_id}, card sm_{card})")
transfer.download(feed.url(pkg.url), archive, size=pkg.size, sha256=pkg.sha256,
                  say=lambda line: print("  " + line))

# 4. unpack and the full check chain (the updater's own extract: links, size caps)
stage = Path(tempfile.mkdtemp(prefix="unpack-", dir=work))
folder = stage / updater.folder_name(pkg)
try:
    updater.extract(archive, folder, pkg.format, pkg.installed_bytes)
except updater.UpdateError as exc:
    sys.exit(f"the engine archive does not unpack cleanly: {exc}")
if transfer.sha256_file(folder / ec.MANIFEST) != pkg.manifest_sha256:
    sys.exit("the package's manifest is not the one the signed feed names")
try:
    component = ec.read_manifest(folder)
except ec.ComponentProblem as exc:
    sys.exit(f"the package manifest is invalid: {exc}")
for name, a, b in (("version", component.version, pkg.version), ("platform", component.platform, pkg.platform),
                   ("backend", component.backend, pkg.backend), ("variant", component.variant, pkg.variant),
                   ("build_id", component.build_id, pkg.build_id), ("archs", set(component.archs), set(pkg.archs))):
    if a != b:
        sys.exit(f"the package says a different {name} than the signed feed ({a!r} vs {b!r})")
outer = ec._verifier
signing.install_component_verifier(trusted)
try:
    ec.verify_signature(component, {ec.ENV_REQUIRE_SIGNED: "1"})
    ec.verify(component, full=True)
except ec.ComponentProblem as exc:
    sys.exit(f"the package failed its signature/file check: {exc}")
finally:
    ec.register_signature_verifier(outer)
why = feedmod.engine_fit_reasons(pkg, hw)
if why:
    sys.exit("; ".join(why))

# 5. the smoke test: the binary loads and answers. LD_LIBRARY_PATH: the package folder
# (its own libraries) — CUDA runtime/cuBLAS come from the pip wheels, which the caller
# installs the same way a --prebuilt setup does.
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = os.pathsep.join(
    [str(folder)] + [str(folder / d) for d in
                     (json.loads((folder / "BUILD.json").read_text(encoding="utf-8")).get("lib_dirs") or [])]
    + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
run = subprocess.run([str(component.exe), "--version"], capture_output=True, text=True, timeout=120, env=env)
if run.returncode != 0:
    sys.exit(f"the engine binary does not run: {(run.stderr or run.stdout).strip()[-300:]}")
print("  " + (run.stdout.strip().splitlines() or ["engine --version ok"])[-1])

# 6. install: the component store (what a run config's "component:..." resolves against)
# and the checkout's engine folder (what a fallback --build setup would reuse). The old
# engine moves to engine.previous, the shape setup.py's install_unpacked leaves.
(components / "engine").mkdir(parents=True, exist_ok=True)
target = components / "engine" / updater.folder_name(pkg)
if target.exists():
    shutil.rmtree(target)
shutil.copytree(folder, target)
if eng.exists() and any(eng.iterdir()) and not (eng / "BUILD.json").exists():
    sys.exit(f"refusing to move {eng}: it holds files without a build stamp")
prev = root / "engine.previous"
if eng.exists():
    shutil.rmtree(prev, ignore_errors=True)
    shutil.move(str(eng), str(prev))
shutil.copytree(target, eng)
for x in ("strata", "strata-vision"):
    if (eng / x).exists():
        (eng / x).chmod(0o755)
stamp = json.loads((eng / "BUILD.json").read_text(encoding="utf-8"))
stamp["source"] = "prebuilt"
(eng / "BUILD.json").write_text(json.dumps(stamp, indent=1), encoding="utf-8")
print(f"  installed: engine {component.version} {component.variant} (build {component.build_id})")
print(f"  component: {target}")
shutil.rmtree(stage, ignore_errors=True)
archive.unlink(missing_ok=True)
PY
  ) || { say "!! the feed engine could not be installed (see above); the source-build path can still serve"; return 1; }
  echo "$STRATA_COMMIT" > "$STRATA_DIR/engine/.collabosm-commit"
  say "feed engine in place: $("$STRATA_DIR/engine/strata" --version 2>&1 | tail -1)"
}

# The CUDA wheels a ready-made engine loads (cuBLAS + runtime), through setup.py's own
# pinned lists — the same call a --prebuilt install makes inside setup. After an install,
# before a start; skipped when the mark says they are already there for this build.
strata_feed_engine_libs() {
  local toolkit="13" meta
  meta="$STRATA_DIR/engine/BUILD.json"
  [ -f "$meta" ] && grep -q '"variant": *"cuda12"' "$meta" && toolkit="12"
  if [ "$(cat "$STRATA_DIR/engine/.collabosm-wheels" 2>/dev/null)" = "cuda$toolkit-$STRATA_COMMIT" ]; then
    say "CUDA wheels already in place (cuda$toolkit)"
    return 0
  fi
  local py="$STRATA_DIR/terminal/.venv/bin/python"
  ( cd "$STRATA_DIR/terminal" && "$py" -c "
import sys; sys.path.insert(0, '.')
import setup
setup.pip_cuda_libs($toolkit)
" ) || { say "!! the CUDA wheels for the feed engine did not install"; return 1; }
  echo "cuda$toolkit-$STRATA_COMMIT" > "$STRATA_DIR/engine/.collabosm-wheels"
}
