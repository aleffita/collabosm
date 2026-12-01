"""Offline safety checks for VM shell adapters in src/collabosm/vm/."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from collabosm.config import VM_DIR

BASH = shutil.which("bash")
if BASH and Path(BASH).parent.name.lower() == "windowsapps":
    BASH = None


def _run_bash(script: str) -> subprocess.CompletedProcess[str]:
    assert BASH is not None
    return subprocess.run([BASH, "-c", script], cwd=VM_DIR, text=True, capture_output=True, timeout=10)


def test_maya_generated_config_validator() -> None:
    script = (VM_DIR / "maya.sh").read_text(encoding="utf-8")
    validator = re.search(r"\n(import json, pathlib, sys\n.*?)\nPY\n", script, re.S)
    assert validator is not None
    with tempfile.TemporaryDirectory() as tmp:
        model_dir = Path(tmp) / "models"
        path = Path(tmp) / "config.json"
        base = {
            "model_name": "glm-5.3-flash",
            "installer": {"quant": "Maya-L"},
            "gpu": [0],
            "env": {"STRATA_GLM_RESERVE_MB": "2048"},
            "args": ["--max-context", "131072", "--glm-pack", str(model_dir / "Maya-L" / "model.gguf")],
        }
        cases = [
            (base, True),
            (dict(base, env={"STRATA_GLM_RESERVE_MB": "700"}), False),
            (dict(base, env={}), False),
            (
                dict(base, args=["--max-context", "32768", "--glm-pack", str(model_dir / "Maya-L" / "model.gguf")]),
                False,
            ),
        ]
        for config, valid in cases:
            path.write_text(json.dumps(config), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-c", validator.group(1), str(path), str(model_dir), "0", "131072", "2048"],
                text=True,
                capture_output=True,
                timeout=10,
            )
            assert (result.returncode == 0) == valid, result.stderr


@pytest.mark.skipif(BASH is None, reason="usable Bash executable required for VM shell syntax checks")
def test_all_vm_shell_scripts_parse() -> None:
    for name in ("maya.sh", "bootstrap.sh", "serve.sh", "strata.sh", "strata-orca.sh", "strata-feed-engine.sh"):
        res = _run_bash(f"bash -n {name}")
        assert res.returncode == 0, f"{name}: {res.stderr}"


@pytest.mark.skipif(BASH is None, reason="usable Bash executable required")
def test_maya_preflight_gates() -> None:
    disk_res = _run_bash(
        r"""
set -e
source ./maya.sh
say() { :; }
uname() { echo Linux; }
df() { printf 'Filesystem 1024-blocks Used Available Capacity Mounted on\n/dev/fake 100 1 100 1%% /content\n'; }
nvidia-smi() { echo CALLED >&2; return 0; }
MAYA_DATA_DIR=/content MAYA_MIN_DISK_GIB=180
if maya_preflight; then exit 2; fi
"""
    )
    assert disk_res.returncode == 0
    assert "CALLED" not in disk_res.stderr

    ctx_res = _run_bash(
        r"""
set -e
source ./maya.sh
say() { :; }
uname() { echo Linux; }
nvidia-smi() { echo CALLED >&2; return 0; }
MAYA_CONTEXT=1048577 MAYA_RESERVE_MB=2048
if maya_preflight; then exit 2; fi
"""
    )
    assert ctx_res.returncode == 0
    assert "CALLED" not in ctx_res.stderr


def test_maya_secret_handling_and_pins() -> None:
    text = (VM_DIR / "maya.sh").read_text(encoding="utf-8")
    assert 'STRATA_API_KEY="$KEY"' in text
    assert "--api-key" not in text
    assert "c189f7ac8114ca039e9643314d1fead014fc6ff5" in text
    assert "f16ee4ba50d8fd2bb726ea1862ca6ca14ba188da" in text
