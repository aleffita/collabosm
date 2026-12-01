#!/usr/bin/env python3
"""Rehearsal for the control plane: emits the log lines provision.py emits, in ~24 s, no card.

Used by --mock and --fake-provision so provisioning, coupling, and UI flows can be
exercised without touching Colab or spending compute units.

    python frontend/fake_provision.py
    COLLABOSM_FAKE_SECONDS=3 python frontend/fake_provision.py
    COLLABOSM_FAKE_FAIL=serve python frontend/fake_provision.py
"""
from __future__ import annotations

import os
import time

SCALE = float(os.environ.get("COLLABOSM_FAKE_SECONDS", "24")) / 24.0
FAIL = os.environ.get("COLLABOSM_FAKE_FAIL", "")
URL = os.environ.get("COLLABOSM_FAKE_VM_URL") or "https://rehearsal-collabosm.trycloudflare.com"
RECIPE = os.environ.get("COLLABOSM_FAKE_RECIPE") or "rehearsal"
CARD = os.environ.get("COLLABOSM_FAKE_CARD_NAME") or "A100-SXM4-80GB"
MODEL = os.environ.get("COLLABOSM_FAKE_MODEL") or "Qwen3.8-Flash-Next"
CTX = os.environ.get("COLLABOSM_FAKE_CTX") or "614224"


def say(text: str) -> None:
    print("[up 00:00:00] %s" % text, flush=True)


def row(text: str) -> None:
    print("  " + text, flush=True)


def hold(seconds: float) -> None:
    time.sleep(max(0.0, seconds * SCALE))


say("recipe %s: %s · ctx=%s" % (RECIPE, CARD, CTX))
hold(1.5)
print("[restore] re-issued token for existing registration: "
      "rehearsal01 accel=A100 shape=HIGH_RAM", flush=True)
hold(1.0)
print("[restore] box: Tesla %s | vram 79.3 GiB | ram 167 GiB | cc 8.0 "
      "| python 3.12 | disk 235.7 GB free" % CARD, flush=True)
hold(1.5)

say("uploading the toolkit")
for name in ("api_server.py", "bootstrap.sh", "serve.sh", "strata-orca.sh",
             "strata-feed-engine.sh", "status.py", "probe_gpu.py"):
    hold(0.3)
    row("ok   %s" % name)
hold(0.8)

say("bootstrapping (runtime=feed)")
print("BOOTSTRAPPING", flush=True)
hold(3.5)

say("waiting up to 50 min for the endpoint")
row("stage:          stage=probing")
row("health:         000")
row("engine_running: False")
row("gpu_MiB:        0, 81920")
hold(2.5)
row("stage:          stage=weights")
row("gpu_MiB:        0, 81920")
hold(3.5)
row("stage:          stage=bootstrapped")
row("stage:          stage=loading")
row("gpu_MiB:        41234, 81920")
hold(3.5)
if FAIL == "serve":
    row("stage:          stage=serve_failed")
    row("health:         000")
    say("!! serve.sh reported stage=serve_failed - see /content/serve.log on the VM")
    raise SystemExit(8)
row("stage:          stage=ready url=%s port=8090" % URL)
row("health:         200")
row("engine_running: True")
row("gpu_MiB:        76481, 81920")
row("tunnel:         %s" % URL)
row('models:         {"data":[{"id":"%s"}]}' % MODEL)
hold(0.8)

say("READY")
say("when you are done: python scripts/provision.py down   (stopping is the whole point)")
