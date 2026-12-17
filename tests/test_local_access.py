"""The client identity belongs to the OS user. A VM only owns a backend key."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from collabosm import local_access
from collabosm.control import ControlPlane
from collabosm.mcp_server import ControlClient
from collabosm.server import create_app


def test_legacy_import_survives_restarts_state_changes_and_rotating_backends(make_control, tmp_settings, tmp_path):
    tmp_settings.state_dir.mkdir()
    (tmp_settings.state_dir / "local-key").write_text("fixture-current\n")
    cp = make_control()
    assert cp.local_key == "fixture-current"
    stable = local_access.local_key_path()
    assert stable.parent != tmp_settings.state_dir
    if os.name == "posix":
        assert stable.stat().st_mode & 0o777 == 0o600
    other = tmp_path / "different"
    other.mkdir()
    (other / "local-key").write_text("fixture-stale")
    cp2 = ControlPlane(tmp_settings.model_copy(update={"state_dir": other}), start_background=False)
    try:
        assert cp2.local_key == cp.local_key == ControlClient("http://127.0.0.1:3020", other).key()
        assert (other / "local-key").read_text() == "fixture-stale"
        with TestClient(create_app(cp2)) as client:
            for backend in (None, "vm-first", "vm-replaced"):
                cp2.state["endpoint"]["key"] = backend
                res = client.post("/control/key", json={})
                assert res.json()["scope"] == "local"
                assert res.json()["base"] == "http://127.0.0.1:3020/v1"
                assert res.json()["key"] == cp.local_key
                assert res.headers["cache-control"] == "no-store"
                assert client.get("/v1/models", headers={"Authorization": f"Bearer {cp.local_key}"}).status_code == 503
                assert client.get("/v1/models", headers={"Authorization": f"Bearer {backend}"}).status_code == 401
    finally:
        cp2.shutdown()


def test_first_start_is_atomic_across_directories(tmp_path):
    with ThreadPoolExecutor(8) as pool:
        keys = set(pool.map(lambda i: local_access.local_identity(tmp_path / str(i)), range(48)))
    assert len(keys) == 1
    assert not list(local_access.local_key_path().parent.glob(".key-init-*"))
    assert local_access.local_key_path().read_text().strip() in keys


def test_missing_or_corrupt_profile_is_never_silently_rotated(tmp_path):
    dest = local_access.local_key_path()
    with pytest.raises(FileNotFoundError):
        local_access.local_identity(tmp_path, create=False)
    dest.parent.mkdir()
    dest.write_text("")
    with pytest.raises(ValueError):
        local_access.local_identity(tmp_path)
    assert dest.read_text() == ""


def test_copy_uses_stdin_only(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(local_access.shutil, "which", lambda _: str(Path("clip.exe")))
    monkeypatch.setattr(local_access.subprocess, "run", lambda args, **kw: calls.append((args, kw)) or SimpleNamespace())
    local_access.copy_local_key("test-clipboard")
    assert calls[0][0] == ["clip.exe"] and calls[0][1]["input"] == b"test-clipboard"
    assert "test-clipboard" not in str(capsys.readouterr())
