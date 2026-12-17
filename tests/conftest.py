"""Test doubles for ControlPlane and FastAPI tests (strictly isolated under tests/)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from collabosm.colab.client import KeepaliveResult
from collabosm.config import ServerSettings
from collabosm.control import ControlPlane


@pytest.fixture(autouse=True)
def private_user_profile(tmp_path, monkeypatch):
    # Exercise cross-state identity without reading or writing the developer's key.
    monkeypatch.setattr("collabosm.local_access.local_key_path", lambda: tmp_path / "user" / "local-key")


class StubColabAuth:
    def __init__(self, stage: str = "connected", account: str = "dev@example.com") -> None:
        self._stage = stage
        self._account = account

    def snapshot(self) -> dict[str, Any]:
        return {
            "stage": self._stage,
            "where": "uv",
            "version": "0.7.4",
            "account": self._account if self._stage == "connected" else None,
            "verified": True if self._stage == "connected" else None,
            "auth_url": None,
            "error": None,
            "log": [],
            "checked_at": time.time(),
        }

    def stage(self) -> str:
        return self._stage

    def ready(self) -> bool:
        return self._stage == "connected"

    def settled(self, timeout: float = 15.0) -> dict[str, Any]:
        return self.snapshot()

    def probe(self) -> dict[str, Any]:
        return self.snapshot()

    def install(self) -> dict[str, Any]:
        return {"ok": True, "code": "colab_checking"}

    def connect(self) -> dict[str, Any]:
        self._stage = "connected"
        return {"ok": True, "code": "colab_authorizing"}

    def cancel(self) -> dict[str, Any]:
        return {"ok": True, "code": "colab_cancelled"}

    def check(self) -> dict[str, Any]:
        return {"ok": True, "code": "colab_checking"}

    def disconnect(self) -> dict[str, Any]:
        self._stage = "signed_out"
        return {"ok": True, "code": "colab_disconnected"}


class StubColabClient:
    def __init__(self) -> None:
        self.sessions: list[dict[str, Any]] = []
        self.files: dict[str, str] = {}
        self.balance_data: dict[str, Any] = {
            "cu": 150.0,
            "rate": 0.0,
            "assignments": 0,
            "checked_at": time.time(),
        }
        self.stopped: list[tuple[str, str | None]] = []

    def fetch_balance(self) -> dict[str, Any]:
        return dict(self.balance_data)

    def list_sessions(self, *, timeout: float = 120.0) -> tuple[list[dict[str, Any]] | None, str, bool]:
        return [dict(s) for s in self.sessions], "stub sessions", False

    def fetch_file(self, session: str, remote_path: str, *, timeout: float = 90.0) -> str | None:
        return self.files.get(remote_path)

    def stop_session(
        self,
        session: str,
        endpoint: str | None = None,
        *,
        on_line: Callable[[str], None] | None = None,
    ) -> int:
        self.stopped.append((session, endpoint))
        self.sessions = [s for s in self.sessions if s.get("name") != session]
        if on_line:
            on_line(f"[down] stopped '{session}'")
        return 0

    def keepalive(
        self,
        session: str,
        endpoint_hint: str | None = None,
        *,
        ping: bool = True,
        heartbeat: bool = False,
    ) -> KeepaliveResult:
        return KeepaliveResult(kind="ok", endpoint=endpoint_hint or "ep-1")


class ScriptedJobHandle:
    def __init__(self, lines: list[str], rc: int = 0) -> None:
        self._lines = lines
        self._rc = rc
        self.terminated = False

    def lines(self) -> list[str]:
        return list(self._lines)

    def wait(self) -> int:
        return self._rc

    def terminate(self) -> None:
        self.terminated = True


class ScriptedLauncher:
    def __init__(
        self,
        lines: list[str] | None = None,
        rc: int = 0,
        on_launch: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.lines = lines or [
            'COLLABOSM_EVENT {"type":"allocation","session":"cli-auto-1","endpoint":"m-s-test-hm-1","created":true}',
            "[up 00:00:01] restoring/creating the A100 box, shape hm (session: collabosm)",
            "[restore] ready: session 'cli-auto-1' -> m-s-test-hm-1",
            "[up 00:00:02] uploading the toolkit",
            "[up 00:00:03] bootstrapping (runtime=wheel)",
            "  stage: stage=loading",
            "  stage: stage=ready url=https://unit-test.trycloudflare.com",
            "[up 00:00:04] READY",
        ]
        self.rc = rc
        self.on_launch = on_launch
        self.launched: list[dict[str, Any]] = []
        self.done = threading.Event()

    def launch_up(
        self, *, session: str, recipe: dict[str, Any], recipes_file: Path
    ) -> tuple[ScriptedJobHandle, str]:
        self.launched.append(dict(recipe))
        if self.on_launch:
            self.on_launch(session or "cli-auto-1", recipe)
        return ScriptedJobHandle(self.lines, self.rc), f"collabosm up --recipe {recipe['id']}"


@pytest.fixture
def tmp_settings(tmp_path: Path) -> ServerSettings:
    return ServerSettings(
        host="127.0.0.1",
        port=3020,
        state_dir=tmp_path / "state",
        open_browser=False,
        create_shortcut=False,
        transport="cloudflare",
    )


@pytest.fixture
def make_control(tmp_settings: ServerSettings):
    created: list[ControlPlane] = []

    def _factory(
        *,
        auth: StubColabAuth | None = None,
        client: StubColabClient | None = None,
        launcher: ScriptedLauncher | None = None,
        http_get: Callable[[str, str | None, float], tuple[int, Any, float | None]] | None = None,
        hf_present: bool = True,
        external_endpoint: str | None = None,
    ) -> ControlPlane:
        settings = tmp_settings.model_copy(update={"external_endpoint": external_endpoint})
        cp = ControlPlane(
            settings,
            colab_auth=auth or StubColabAuth(),
            colab_client=client or StubColabClient(),
            launcher=launcher or ScriptedLauncher(),
            http_get=http_get or (lambda _u, _k, _t: (200, {"data": [{"id": "test-model"}]}, 12.0)),
            hf_checker=lambda: hf_present,
            start_background=False,
        )
        created.append(cp)
        return cp

    yield _factory
    for cp in created:
        cp.shutdown()
