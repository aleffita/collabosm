"""Exercise real Bash adapters with fake external tools; no paid GPU or downloads."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from collabosm.config import VM_DIR
from tests.test_runtime_spec import BASH

pytestmark = pytest.mark.skipif(BASH is None or os.name == "nt", reason="POSIX bash required")


@pytest.mark.parametrize("failure", ["", "artifacts", "install", "kernel-artifacts", "kernels", "import", "check"])
def test_pinned_installer_repeat_run_and_failure_propagation(tmp_path: Path, failure: str) -> None:
    assert BASH is not None
    runtime = tmp_path / "runtime"
    tools = runtime / "venv/bin"
    tools.mkdir(parents=True)
    runner = tools / "python"
    runner.write_text(
        '#!/bin/sh\nif [ "$2" = vllm-check ]; then event=check; else event=import; fi\n'
        'echo "$event" >> "$CALLS"\n[ "$FAILURE" != "$event" ]\n'
    )
    runner.chmod(0o755)
    executable = tools / "vllm"
    executable.write_text("#!/bin/sh\necho kernels >> \"$CALLS\"\n[ \"$FAILURE\" != kernels ]\n")
    executable.chmod(0o755)
    script = r'''
set -euo pipefail
source "$ADAPTER"
say() { printf '%s\n' "$*"; }
nvidia-smi() {
  if [[ "$*" == *driver_version* ]]; then echo 595.45; else echo 8.9; fi
}
python3() {
  if [ "$2" = fingerprint ]; then echo pinned-identity; return 0; fi
  if [ "$2" = vllm-kernels ]; then
    echo kernel-artifacts >> "$CALLS"
    [ "$FAILURE" != kernel-artifacts ] || return 1
    touch "$VLLM_RUNTIME_DIR/kernels.lock"
    return 0
  fi
  echo artifacts >> "$CALLS"
  [ "$FAILURE" != artifacts ] || return 1
  touch "$VLLM_RUNTIME_DIR/requirements.lock"
}
uv() {
  if [ "$2" = install ]; then
    [[ "$*" == *--require-hashes* && "$*" == *--no-deps* ]] || return 90
    echo kernels >> "$CALLS"; [ "$FAILURE" != kernels ]; return
  fi
  echo install >> "$CALLS"
  [ "$FAILURE" != install ]
}
before=$PWD
if vllm_install_runtime; then first=0; else first=$?; fi
[ "$PWD" = "$before" ] || exit 90
if [ -z "$FAILURE" ]; then
  [ "$first" = 0 ] || exit 91
  vllm_install_runtime
else
  [ "$first" != 0 ] || exit 92
  [ ! -f "$VLLM_RUNTIME_DIR/.runtime-ready" ] || exit 93
fi
'''
    calls = tmp_path / "calls"
    result = subprocess.run(
        [BASH, "-c", script],
        env=dict(os.environ, ADAPTER=str(VM_DIR / "vllm.sh"), VLLM_RUNTIME_DIR=str(runtime),
                 CALLS=str(calls), FAILURE=failure),
        cwd=tmp_path, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    recorded = calls.read_text().splitlines()
    expected = ["artifacts", "install", "kernel-artifacts", "kernels", "import", "check"]
    if failure:
        event = "install" if failure == "install" else failure
        assert recorded == expected[: expected.index(event) + 1]
    else:
        assert recorded == expected + ["import", "check"]


def test_llama_auto_never_compiles_after_artifact_failure(tmp_path: Path) -> None:
    assert BASH is not None
    script = r'''
set -euo pipefail
source "$ADAPTER"
say() { :; }
llama_release_install() { echo artifacts >> "$CALLS"; return 1; }
llama_build_install() { echo build >> "$CALLS"; return 0; }
if llama_install_engine; then exit 91; fi
'''
    calls = tmp_path / "calls"
    result = subprocess.run(
        [BASH, "-c", script],
        env=dict(os.environ, ADAPTER=str(VM_DIR / "llamacpp.sh"), LLAMA_ENGINE_SOURCE="auto",
                 LLAMA_DIR=str(tmp_path / "llama"), CALLS=str(calls)),
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert calls.read_text().splitlines() == ["artifacts"]
