"""Exercise the exact Python payload that runs inside the disposable VM."""

import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from collabosm.colab.provisioner import START_BOOTSTRAP
from collabosm.config import VM_DIR


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ("BOOTSTRAP_FAILED: first", "[boot] transfer at 57%", "bootstrap_running"),
        ("BOOTSTRAP_FAILED: first", "BOOTSTRAP_OK", "bootstrap_ok"),
        ("BOOTSTRAP_OK", "BOOTSTRAP_FAILED: second", "bootstrap_failed"),
        ("BOOTSTRAP_OK", "quoted BOOTSTRAP_FAILED example", "bootstrap_running"),
        ("BOOTSTRAP_OK", "", "bootstrap_running"),
    ],
)
def test_only_latest_bootstrap_counts(old, new, expected, tmp_path):
    log = tmp_path / "bootstrap.log"
    log.write_text(f"--- bootstrap attempt 41.5 ---\n{old}\n--- bootstrap attempt 42.5 ---\n{new}\n")
    script = (VM_DIR / "bootstrap_ok.py").read_text().replace('"/content/bootstrap.log"', repr(str(log)))
    out = subprocess.check_output([sys.executable, "-c", script], text=True)
    assert out.splitlines()[0] == expected
    assert old not in out
    assert START_BOOTSTRAP.index("log.flush()") < START_BOOTSTRAP.index("proc = subprocess.Popen")


def run_transfer(monkeypatch, tmp_path, failures, status=429, headers=None):
    script = (VM_DIR / "basalt_qwen4.sh").read_text()
    code = script.split('"$BASALT_MODEL_FILE" "$stage" <<\'PY\'\n', 1)[1].split("\nPY\n", 1)[0]
    waits = []
    calls = []
    monkeypatch.setattr(sys, "argv", ["-", "repo", "pinned", "weights", str(tmp_path)])
    monkeypatch.setattr(time, "sleep", waits.append)

    def download(**kw):
        target = Path(kw["local_dir"]) / (kw["filename"] + ".incomplete")
        assert kw == {"repo_id": "repo", "revision": "pinned", "filename": "weights", "local_dir": str(tmp_path)}
        calls.append(target.read_bytes() if target.exists() else b"")
        if len(calls) <= failures:
            target.write_bytes(b"part")
            error = RuntimeError("private-URL-must-not-be-logged")
            error.response = SimpleNamespace(status_code=status, headers=headers or {})
            raise error

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    result = 0
    try:
        exec(code, {"__name__": "__main__"})
    except SystemExit as stop:
        result = stop.code
    return calls, waits, result


def test_backoff_resumes_same_pin_without_logging_failing_url(tmp_path, monkeypatch, capsys):
    assert run_transfer(monkeypatch, tmp_path, 2, headers={"RateLimit": '"resolvers";r=0;t=91'}) == (
        [b"", b"part", b"part"], [92, 120], 0
    )
    assert "private-URL" not in capsys.readouterr().out


@pytest.mark.parametrize("status", [401, 403, 404])
def test_permanent_failures_do_not_retry(tmp_path, monkeypatch, status):
    assert run_transfer(monkeypatch, tmp_path, 8, status) == ([b""], [], 1)


def test_server_backoff_and_retries_are_bounded(tmp_path, monkeypatch):
    assert run_transfer(monkeypatch, tmp_path, 8, 503) == ([b"", b"part", b"part", b"part"], [5, 10, 20], 1)
    assert run_transfer(monkeypatch, tmp_path, 1, 429, {"Retry-After": "900"}) == ([b"part"], [], 1)
