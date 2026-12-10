from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from collabosm.control import _SubprocessJobHandle
from collabosm.credentials import accepts, new_key, rotate
from collabosm.lifecycle import load_allocation, save_allocation
from collabosm.server import create_app
from collabosm.transport import SSHTransport
from tests.conftest import ScriptedLauncher, StubColabClient
from tests.test_control import _wait


@pytest.mark.skipif(os.name == "nt", reason="Colab provisioning runs on WSL using POSIX process groups")
def test_abort_terminates_provisioner_cli_child():
    worker = """
import signal
import sys

def stopped(*_):
    print('child stopped', flush=True)
    sys.exit(0)

signal.signal(signal.SIGTERM, stopped)
print('ready', flush=True)
signal.pause()
"""
    parent = "import subprocess, sys; subprocess.run([sys.executable, '-u', '-c', sys.argv[1]])"
    with subprocess.Popen(
        [sys.executable, "-u", "-c", parent, worker],
        stdout=subprocess.PIPE, text=True, start_new_session=True,
    ) as process:
        try:
            assert process.stdout.readline() == "ready\n"
            _SubprocessJobHandle(process).terminate()
            out, _ = process.communicate(timeout=5)
            assert process.returncode == -signal.SIGTERM
            assert out == "child stopped\n"
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)


def test_public_keys_expiry_revocation_and_generation(tmp_path):
    path = tmp_path / "keys.json"
    first, old = rotate(path)
    second, new = rotate(path)
    assert first["generation"] != second["generation"]
    assert accepts(first, old) and not accepts(second, old) and accepts(second, new)
    row, token = new_key("temporary", expires_at=100)
    assert accepts({"keys": [row]}, token, now=99)
    assert not accepts({"keys": [row]}, token, now=100)
    row["revoked_at"] = 99
    assert not accepts({"keys": [row]}, token, now=99)
    assert new not in path.read_text()


def test_allocation_and_local_key_survive_restart(make_control, tmp_settings):
    cp = make_control()
    key = cp.local_key
    save_allocation(tmp_settings.state_dir, {"session": "auto123", "endpoint": "ep-1", "created": True})
    again = make_control()
    assert again.local_key == key
    assert again.session == "auto123"
    assert load_allocation(tmp_settings.state_dir)["endpoint"] == "ep-1"


@pytest.mark.skipif(os.name == "nt", reason="Colab SSH transport runs in WSL")
def test_replaced_ssh_master_uses_current_receipt(tmp_path, monkeypatch):
    transport = SSHTransport(tmp_path)
    transport.folder.mkdir()
    transport.endpoint = "ep-1"
    transport.base = "http://127.0.0.1:9000"
    current = "http://127.0.0.1:9001"
    (transport.folder / "test.json").write_text(json.dumps({
        "endpoint": "ep-1", "remote_port": 8090, "base": current,
    }))

    def check(args, **_kwargs):
        assert args[3:5] == ["-O", "check"]
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", check)
    assert transport._ensure_locked("s", "ep-1", 8090, "test", recover_stale=False) == current
    assert transport.base == current


def test_failed_runtime_preserves_identity_and_open_billing(make_control):
    client = StubColabClient()
    event = 'COLLABOSM_EVENT {"type":"allocation","session":"auto123","endpoint":"ep-1","created":true}'
    cp = make_control(client=client, launcher=ScriptedLauncher(lines=[event], rc=8))
    cp.select("l4/qwen4-35b-a3b-orca-33g", confirm=True)
    assert _wait(lambda: cp.state["stage"] == "failed")
    assert not client.stopped and cp.ledger.has_open
    assert cp.session == "auto123"


@pytest.mark.parametrize("still_present", [True, False])
def test_nonzero_stop_exit_reconciles_by_exact_endpoint(make_control, still_present):
    class RefusingClient(StubColabClient):
        def stop_session(self, *_args, **_kwargs):
            return 1

    client = RefusingClient()
    client.sessions = [{"name": "other", "endpoint": "ep-2"}]
    if still_present:
        client.sessions.append({"name": "auto123", "endpoint": "ep-1"})
    cp = make_control(client=client)
    cp.session, cp.known_endpoint = "auto123", "ep-1"
    cp.ledger.open_session("profile", 2.0)
    cp.state["stage"] = "ready"
    cp.stop()
    assert _wait(lambda: cp.state["stage"] == ("failed" if still_present else "stopped"))
    assert cp.ledger.has_open is still_present


def test_local_auth_requires_correct_key_or_same_origin_browser_cookie(make_control):
    cp = make_control()
    client = TestClient(create_app(cp))
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer " + cp.local_key}).status_code == 503
    client.get("/")
    assert client.get("/v1/models").status_code == 503


def test_preferences_are_validated_persisted_and_invalidate_confirmation(make_control):
    cp = make_control()
    cp.state["confirm"] = {"recipe": "old"}
    assert cp.preferences({"on_start_failure": "release_created", "transport": "ssh"})["ok"]
    assert cp.state["confirm"] is None
    again = make_control()
    assert again.settings.on_start_failure == "release_created"
    assert json.loads((cp.state_dir / "preferences.json").read_text())["transport"] == "ssh"
