"""Tests for ControlPlane state machine using clean DI (no production mock flags)."""

from __future__ import annotations

import json
import time

from tests.conftest import ScriptedLauncher, StubColabAuth, StubColabClient


def _wait(pred, timeout: float = 5.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_confirmation_gate_and_cancel(make_control) -> None:
    cp = make_control()
    res = cp.select("l4/qwen38-fn-orca", confirm=False, overrides={"context": 1048576})
    assert res["ok"] is True
    assert res["code"] == "confirm_required"
    assert res["warning"]["context"] == 1048576
    assert res["warning"]["cu_per_hour"] == 1.71
    assert cp.status()["stage"] == "idle"
    assert cp.status()["confirm"] is not None

    cancel = cp.cancel()
    assert cancel == {"ok": True, "code": "cancelled"}
    assert cp.status()["confirm"] is None


def test_select_blocks_when_hf_token_missing_on_gated_recipe(make_control) -> None:
    cp = make_control(hf_present=False)
    res = cp.select("l4/qwen38-fn-orca", confirm=False)
    assert res["ok"] is False
    assert res["code"] == "hf_token"


def test_select_blocks_when_colab_signed_out(make_control) -> None:
    cp = make_control(auth=StubColabAuth(stage="signed_out"))
    res = cp.select("a100-40g/qwen38-27b", confirm=False)
    assert res["ok"] is False
    assert res["code"] == "colab_setup"


def test_full_launch_couple_ready_and_stop_lifecycle(make_control) -> None:
    client = StubColabClient()
    url = "https://unit-test.trycloudflare.com"

    def _on_launch(session: str, _recipe: dict) -> None:
        client.sessions = [{"name": session, "endpoint": "m-s-test-hm-1", "hardware": "A100"}]
        client.files["/content/endpoint.json"] = json.dumps(
            {"url": url, "key": "sk-vm-secret", "recipe": "a100-40g/qwen38-27b"}
        )

    def _http(req_url: str, _key: str | None, _timeout: float):
        if req_url.endswith("/health"):
            return 200, {"ok": True}, 14.0
        if req_url.endswith("/v1/models"):
            return 200, {"data": [{"id": "qwen3.8-27b"}]}, 12.0
        if req_url.endswith("/v1/status"):
            return 200, {"recipe": "a100-40g/qwen38-27b", "cache_max_tokens": 614224}, 15.0
        return 404, None, 10.0

    launcher = ScriptedLauncher(on_launch=_on_launch)
    cp = make_control(client=client, launcher=launcher, http_get=_http)

    res = cp.select("a100-40g/qwen38-27b", confirm=True, overrides={"context": 786432})
    assert res["ok"] is True
    assert res["code"] == "started"

    assert _wait(
        lambda: cp.status()["stage"] == "ready"
        and cp.backend_base() == url
        and cp.status()["endpoint"]["key"] is True
    )
    st = cp.status()
    assert st["live_model"] == "qwen3.8-27b"
    assert st["endpoint"]["key"] is True  # boolean only in /control/status, never the secret!
    assert cp.reveal_key()["key"] == "sk-vm-secret"
    assert launcher.launched[0]["overrides"]["CACHE_SIZE"] == "786432"

    stop_res = cp.stop("manual")
    assert stop_res["ok"] is True
    assert _wait(lambda: cp.status()["stage"] == "stopped")
    assert len(client.stopped) == 1
    assert len(cp.status()["ledger"]) == 1


def test_failed_provisioning_preserves_allocation_by_default(make_control) -> None:
    client = StubColabClient()
    launcher = ScriptedLauncher(lines=["[up 00:00:01] !! bootstrap reported failure"], rc=1)
    cp = make_control(client=client, launcher=launcher)

    res = cp.select("a100-40g/qwen38-27b", confirm=True)
    assert res["ok"] is True
    assert _wait(
        lambda: cp.status()["stage"] == "failed"
        and (cp.status().get("note") or {}).get("a", {}).get("autostop") == "preserved"
    )
    assert len(client.stopped) == 0
    assert not cp.ledger.has_open


def test_basalt_unloaded_health_keeps_allocation_and_blocks_coupling(make_control) -> None:
    client = StubColabClient()
    recipe = "l4/qwen4-35b-a3b-orca-33g-basalt"
    loaded = False
    model_probes = 0

    def on_launch(session: str, _recipe: dict) -> None:
        client.sessions = [{"name": session, "endpoint": "m-s-test-hm-1", "hardware": "L4"}]
        client.files["/content/endpoint.json"] = json.dumps(
            {"url": "https://unit-test.trycloudflare.com", "key": "test-backend-key", "recipe": recipe}
        )

    def http_get(url: str, _key: str | None, _timeout: float):
        nonlocal model_probes
        if url.endswith("/health"):
            return 200, {"status": "ok", "service": "basalt", "loaded": loaded}, 12.0
        if url.endswith("/v1/models"):
            model_probes += 1
            return 200, {"data": [{"id": "Qwen4"}]}, 12.0
        return 404, None, 12.0

    cp = make_control(client=client, launcher=ScriptedLauncher(on_launch=on_launch), http_get=http_get)
    assert cp.select(recipe, confirm=True)["code"] == "started"
    assert _wait(lambda: cp.status()["stage"] == "failed")
    assert not model_probes
    assert cp.ledger.has_open and not client.stopped

    loaded = True
    assert cp.couple()["code"] == "coupled"
    assert model_probes == 1 and cp.status()["live_model"] == "Qwen4"

def test_parent_discovery_shares_ssh_master_with_isolated_worker(tmp_settings):
    from collabosm.control import ControlPlane

    cp = ControlPlane(tmp_settings, colab_auth=StubColabAuth(), start_background=False)
    try:
        assert cp._client._ssh_transport is cp._ssh
        assert cp._ssh.folder == tmp_settings.state_dir / "ssh"
    finally:
        cp.shutdown()
