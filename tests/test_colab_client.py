"""Unit tests for ColabClient kernel execution resilience and transient 503 retries."""

from __future__ import annotations

import sys
import threading
import types
from types import SimpleNamespace

from collabosm.colab.client import ColabClient
from collabosm.colab.provisioner import START_BOOTSTRAP, ColabProvisioner


def _install_fake_colab_cli(monkeypatch, *, runtime_cls, client_obj, session_record=None):
    store = SimpleNamespace(
        get=lambda name: session_record,
        add=lambda rec: None,
    )
    history = SimpleNamespace(log_event=lambda *args, **kwargs: None)
    state_mod = types.ModuleType("colab_cli.common")
    state_mod.state = SimpleNamespace(store=store, client=client_obj, history=history)

    runtime_mod = types.ModuleType("colab_cli.runtime")
    runtime_mod.ColabRuntime = runtime_cls

    class _FakeColabRequestError(Exception):
        def __init__(self, msg: str, *, status_code: int | None = None, response_body: str = "") -> None:
            super().__init__(msg)
            self.status_code = status_code
            self.response_body = response_body

    class _FakeTooManyAssignmentsError(Exception):
        pass

    class _FakeShape:
        HIGH_RAM = "hm"
        STANDARD = "st"

    client_mod = types.ModuleType("colab_cli.client")
    client_mod.ColabRequestError = _FakeColabRequestError
    client_mod.TooManyAssignmentsError = _FakeTooManyAssignmentsError
    client_mod.Shape = _FakeShape

    session_mod = types.ModuleType("colab_cli.commands.session")
    session_mod.Accelerator = SimpleNamespace(L4=SimpleNamespace(value="L4"), T4=SimpleNamespace(value="T4"))
    session_mod.Variant = SimpleNamespace(GPU="GPU")

    state_pkg = types.ModuleType("colab_cli.state")

    class _FakeSessionState:
        def __init__(self, **kwargs) -> None:
            self.__dict__.update(kwargs)

    state_pkg.SessionState = _FakeSessionState

    root_pkg = types.ModuleType("colab_cli")
    cmds_pkg = types.ModuleType("colab_cli.commands")

    for name, mod in (
        ("colab_cli", root_pkg),
        ("colab_cli.common", state_mod),
        ("colab_cli.runtime", runtime_mod),
        ("colab_cli.client", client_mod),
        ("colab_cli.commands", cmds_pkg),
        ("colab_cli.commands.session", session_mod),
        ("colab_cli.state", state_pkg),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    return _FakeColabRequestError


def test_exec_code_refreshes_token_and_handles_timeout(monkeypatch) -> None:
    monkeypatch.setenv("COLLABOSM_EXEC_TRANSPORT", "kernel")
    calls: list[tuple[str, str]] = []

    class _FakeRuntime:
        def __init__(self, url, token, **_kw) -> None:
            calls.append((url, token))

        def execute_code(self, code: str, *, timeout: float = 10.0):
            if "hang" in code:
                threading.Event().wait(0.5)
                return []
            return [{"output_type": "stream", "name": "stdout", "text": "OK\n"}]

        def stop(self) -> None:
            pass

    rec = SimpleNamespace(endpoint="ep-1", url="https://old", token="old-tok", kernel_id="k1", session_id="s1")
    assignment = SimpleNamespace(
        endpoint="ep-1",
        runtime_proxy_info=SimpleNamespace(url="https://fresh", token="fresh-tok"),
    )
    fake_client = SimpleNamespace(list_assignments=lambda: [assignment])
    _install_fake_colab_cli(monkeypatch, runtime_cls=_FakeRuntime, client_obj=fake_client, session_record=rec)

    client = ColabClient()
    ok, out = client.exec_code("collabosm", "print('OK')", timeout=1.0, refresh=True)
    assert ok is True
    assert out == "OK\n"
    assert calls[-1] == ("https://fresh", "fresh-tok")

    ok_to, out_to = client.exec_code("collabosm", "# hang", timeout=0.05, refresh=False)
    assert ok_to is False
    assert "timed out" in out_to


def test_new_uses_cli_generated_identity_without_name(monkeypatch) -> None:
    _install_fake_colab_cli(monkeypatch, runtime_cls=object, client_obj=SimpleNamespace())
    from colab_cli.common import state
    records = {}
    state.store.list = lambda: records.copy()
    state.store.get = records.get
    calls = []

    def allocate(args, _emit):
        calls.append(args)
        records["a1b2c3"] = SimpleNamespace(name="a1b2c3", endpoint="ep-l4", accelerator="L4", machine_shape="STANDARD")
        return 0, "a1b2c3"
    client = ColabClient()
    monkeypatch.setattr(client, "_run_allocation_cli", allocate)
    rc, result = client.restore_or_create(accelerator="L4", shape="st", verify=False)
    assert rc == 0
    assert calls == [["new", "--gpu", "L4"]]
    assert result["session"] == "a1b2c3"
    assert result["created"] is True


def test_allocation_error_is_not_retried_or_automatically_stopped(monkeypatch) -> None:
    _install_fake_colab_cli(monkeypatch, runtime_cls=object, client_obj=SimpleNamespace())
    from colab_cli.common import state
    state.store.list = lambda: {}
    client = ColabClient()
    calls = []
    monkeypatch.setattr(client, "_run_allocation_cli", lambda args, _emit: (calls.append(args) or (1, "a1b2c3")))
    rc, result = client.restore_or_create(accelerator="L4", shape="st", verify=False)
    assert rc == 1 and result["allocation_unknown"]
    assert len(calls) == 1


def test_allocation_reports_cli_identity_before_request_finishes(monkeypatch, tmp_path) -> None:
    marker = tmp_path / "saw-announcement"
    code = """
from pathlib import Path
import sys
import time

print("[colab] Creating session 'a1b2c3'...", flush=True)
deadline = time.monotonic() + 5
while not Path(sys.argv[1]).is_file():
    if time.monotonic() >= deadline:
        raise SystemExit(9)
    time.sleep(0.02)
print("WARNING: Assignment request failed; retrying in 10s", file=sys.stderr)
print("Debug request headers skipped", file=sys.stderr)
"""
    monkeypatch.setattr(
        "collabosm.colab.client.colab_cli_argv", lambda: [sys.executable, "-u", "-c", code, str(marker)],
    )
    seen = []

    def emit(line):
        seen.append(line)
        if "waiting for assignment" in line:
            marker.touch()

    rc, name = ColabClient()._run_allocation_cli([], emit)
    assert (rc, name) == (0, "a1b2c3")
    assert seen == [
        "[allocation] CLI session a1b2c3; waiting for assignment",
        "[allocation] Colab CLI will retry in 10 s",
    ]


def test_start_bootstrap_uses_detached_popen() -> None:
    assert "start_new_session=True" in START_BOOTSTRAP
    assert "close_fds=True" in START_BOOTSTRAP
    assert "source /content/collabosm_env.sh" in START_BOOTSTRAP


def test_provisioner_normalizes_composable_overrides(monkeypatch) -> None:
    seen: list[str] = []
    monkeypatch.setattr("collabosm.colab.provisioner.hf_token", lambda: ("hf_dummy", "test"))

    class _AbortClient(ColabClient):
        def restore_or_create(self, *_a, **_kw):
            return 4, {}

    prov = ColabProvisioner(client=_AbortClient())
    rc = prov.up(
        recipe_id="l4/qwen38-fn-orca",
        overrides={"context": "1048576", "drafting": "off"},
        on_line=seen.append,
    )
    assert rc == 4
    assert any("context=1048576" in line and "drafting=off" in line for line in seen)
