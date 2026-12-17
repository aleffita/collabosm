"""Lifecycle tests exercise the real control logic with isolated Colab doubles."""

import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from collabosm import recipes
from collabosm.server import create_app

RID = "l4/qwen4-35b-a3b-orca-33g-basalt"
ARGS = {"context": 1048576, "disk_cache_mib": 20480, "max_running": 4, "spec": 8}


def ready(cp):
    base = next(row for row in cp.recipes if row["id"] == RID)
    overrides = recipes.normalize_overrides(base, ARGS)
    profile = cp._profile_id({**base, "env": {**base["env"], **overrides}, "overrides": overrides})
    cp.session, cp.known_endpoint = "test-session", "test-endpoint"
    cp.allocation = {"session": cp.session, "endpoint": cp.known_endpoint, "recipe": RID,
                     "requested_profile": profile}
    cp.state.update(stage="ready", selected=RID, live_model="Qwen4", link={"ok": True},
                    endpoint={"key": "fixture", "base": "http://127.0.0.1:8080/v1"},
                    runtime_configuration={"COLLABOSM_PROFILE_ID": profile, "ENGINE": "basalt-qwen4"})
    cp.ledger.open_session(RID, 2.73)
    cp.charge_started = time.time()
    return profile


def test_preferences_skip_idle_only_and_persist(make_control):
    cp = make_control()
    now = time.time()
    cp.last_activity = now - 3600
    assert cp._idle_now(now) == 3600
    assert cp.preferences({"keep_warm": True})["ok"]
    assert cp._idle_now(now) is None and not cp._in_use(now)
    assert cp.status()["keep_warm"]
    assert make_control().settings.keep_warm
    with pytest.raises(ValueError):
        cp.preferences({"keep_warm": "false"})
    assert cp.preferences({"keep_warm": False})["ok"]
    assert cp._idle_now(now) == 3600


@pytest.mark.parametrize("stop_for", ["budget", "max_hours", None])
def test_warm_budget_duration_and_idle_independent(make_control, monkeypatch, stop_for):
    cp = make_control()
    ready(cp)
    assert cp.preferences({"keep_warm": True, "max_session_h": 1, "budget_cu": 10})["ok"]
    cp.last_activity -= 8000
    if stop_for == "budget":
        cp.ledger.data["closed_cu"] = 10
    if stop_for == "max_hours":
        cp.charge_started -= 3700
    calls = []
    ticks = iter([False, True])
    monkeypatch.setattr(cp._stop_event, "wait", lambda _: next(ticks))
    monkeypatch.setattr(cp, "stop", lambda reason, expected_endpoint=None: calls.append((reason, expected_endpoint)))
    cp._watch()
    assert calls == ([] if stop_for is None else [(stop_for, cp.known_endpoint)])
    assert cp.status()["idle_left_s"] is None


def test_concurrent_apply_launches_once(make_control, monkeypatch):
    cp = make_control()
    jobs = []

    def begin(recipe):
        cp.job_recipe = recipe
        jobs.append(recipe)
    monkeypatch.setattr(cp, "_start_job", begin)
    with ThreadPoolExecutor(8) as pool:
        out = list(pool.map(lambda _: cp.select(RID, confirm=True, overrides=ARGS)["code"], range(24)))
    assert out.count("started") == 1
    assert out.count("in_progress") == 23
    assert len(jobs) == 1
    assert cp.select(RID, confirm=True, overrides={**ARGS, "spec": 4})["code"] == "busy"
    assert cp.select(RID, confirm=True, overrides=ARGS, force_restart=True)["code"] == "busy"


def test_apply_ready_same_receipt_is_idempotent_across_routes(make_control, monkeypatch):
    cp = make_control()
    ready(cp)
    jobs = []
    monkeypatch.setattr(cp, "_start_job", jobs.append)
    args = {"overrides": dict(reversed(list(ARGS.items()))), "confirm": True}
    epoch = cp.epoch
    with TestClient(create_app(cp)) as c:
        preview = c.post("/control/select", json={"recipe": RID, "overrides": ARGS}).json()["warning"]
        assert preview["reuse_runtime"] and not preview["restart_runtime"]
        assert c.post("/control/select", json={"recipe": RID, **args}).json()["code"] == "already_ready"
        req = {"model": RID.split("/")[1], **args}
        assert c.post("/control/runtime/apply", json=req).json()["code"] == "already_ready"
        assert c.post("/control/runtime/apply", json={**req, "force_restart": "true"}).status_code == 422
        assert not jobs and epoch == cp.epoch and not cp._client.stopped
        assert c.post("/control/runtime/apply", json={**req, "force_restart": True}).json()["code"] == "started"
    assert len(jobs) == 1 and jobs[0]["restart_runtime"]


def test_active_inference_blocks_accidental_changes(make_control):
    cp = make_control()
    ready(cp)
    cp.request_started()
    assert cp.select(RID, True, ARGS)["code"] == "already_ready"
    assert cp.select(RID, True, {**ARGS, "spec": 4})["code"] == "busy"
    assert cp.select(RID, True, ARGS, force_restart=True)["code"] == "busy"
    assert cp.stop_runtime()["code"] == cp.stop()["code"] == "busy"
    assert not cp._client.stopped and cp.state["stage"] == "ready"
    cp.request_finished()


def test_failed_monitor_resumes_only_its_own_request(make_control, monkeypatch):
    cp = make_control()
    ready(cp)
    cp.state["stage"] = "failed"
    normal = cp.select(RID, overrides=ARGS)["warning"]
    assert normal["resume_runtime"] and not normal["restart_runtime"]
    assert cp.select(RID, overrides={**ARGS, "spec": 4})["warning"]["restart_runtime"]
    jobs = []
    monkeypatch.setattr(cp, "_start_job", jobs.append)
    assert cp.select(RID, True, ARGS)["ok"] and not jobs[0]["restart_runtime"]
    assert not cp._client.stopped


def test_confirmation_needs_live_identity_and_engine(make_control, monkeypatch):
    cp = make_control()
    ready(cp)
    monkeypatch.setenv("BASALT_MAX_RUNNING", "1")  # explicit override wins
    assert cp.select(RID, overrides=ARGS)["warning"]["reuse_runtime"]
    monkeypatch.setenv("PORT", "9876")
    assert cp.select(RID, overrides=ARGS)["warning"]["restart_runtime"]
    monkeypatch.delenv("PORT")
    cp.state["link"]["ok"] = False
    assert not cp.select(RID, overrides=ARGS)["warning"]["reuse_runtime"]
    cp.state["link"]["ok"] = True
    cp.state["runtime_configuration"] = {}
    assert not cp.select(RID, overrides=ARGS)["warning"]["reuse_runtime"]
    cp.known_endpoint = "new"
    assert cp.select(RID, True, ARGS)["code"] == "allocation_changed"
    assert not cp._client.stopped

def test_same_profile_down_link_only_reconnects(make_control, monkeypatch):
    import threading
    cp = make_control()
    ready(cp)
    cp.state["link"]["ok"] = False
    connected = threading.Event()
    monkeypatch.setattr(cp, "couple", lambda reason: connected.set())
    assert cp.select(RID, overrides=ARGS)["warning"]["restart_runtime"] is False
    assert cp.select(RID, True, ARGS)["code"] == "reconnecting"
    assert connected.wait(timeout=2)
    assert cp.job_recipe is None and not cp._client.stopped


def test_sdk_and_cli_cannot_certify_absence_on_incomplete_data(monkeypatch):
    from types import SimpleNamespace

    from collabosm.colab import client
    records = {"box": SimpleNamespace(endpoint="ep", token="redacted-in-tests")}
    listed = [SimpleNamespace(endpoint="ep", accelerator=SimpleNamespace(value="L4"), url="private")]
    rows = client._session_rows(listed, records)
    assert rows == [{"name": "box", "endpoint": "ep", "hardware": "L4"}]
    monkeypatch.delenv("COLAB", raising=False)
    monkeypatch.setattr(client, "_sdk_sessions", lambda: rows)
    cp = client.ColabClient()
    assert cp.list_sessions()[0] == rows
    monkeypatch.setattr(client, "_sdk_sessions", lambda: 1 / 0)
    monkeypatch.setattr(cp, "run_cli", lambda *a, **kw: (124, "No active sessions found"))
    assert cp.list_sessions()[0] is None
    monkeypatch.setattr(cp, "run_cli", lambda *a, **kw: (0, "L4"))
    assert cp.list_sessions()[0] is None
    monkeypatch.setattr(cp, "run_cli", lambda *a, **kw: (0, "No active sessions found"))
    assert cp.list_sessions()[0] == []


def test_reused_cli_label_cannot_retarget_shutdown(make_control):
    cp = make_control()
    ready(cp)
    cp._client.sessions = [{"name": cp.session, "hardware": "L4", "endpoint": "changed"}]
    assert not cp._probe_sessions()[0]["ours"]
    assert cp.known_endpoint == "test-endpoint"
    cp.known_endpoint = "changed"
    assert not cp._run_down()
    assert not cp._client.stopped and cp.ledger.has_open


def test_continuous_renewal_preserves_profile_and_ignores_advisory_limits(make_control, monkeypatch):
    cp = make_control()
    ready(cp)
    cp.allocation["owned"] = True
    cp.state["runtime_configuration"].update(BASALT_CONTEXT=1048576, BASALT_DISK_CACHE_MIB=20480,
                                            BASALT_MAX_RUNNING=4, BASALT_SPEC=8)
    cp.preferences({"continuous": True, "max_session_h": 1, "budget_cu": 1})
    cp.charge_started -= 7600
    cp.ledger.data["closed_cu"] = 5
    cp.last_activity -= 7200
    ticks = iter([False, True])
    monkeypatch.setattr(cp._stop_event, "wait", lambda _: next(ticks))
    monkeypatch.setattr(cp, "stop", lambda *a, **kw: pytest.fail("unexpected release"))
    cp._watch()
    cp.absent_since = time.time() - 85
    cp.couple("rediscover")
    assert cp.renewal["settings"] == ARGS
    assert cp.renewal["recipe"] == RID
    jobs = []
    monkeypatch.setattr(cp, "_start_job", jobs.append)
    cp._recover()
    cp._recover()
    assert len(jobs) == 1 and jobs[0]["requested_settings"] == ARGS
    assert not cp._client.stopped


def test_continuous_manual_stop_and_ambiguous_inventory(make_control):
    cp = make_control()
    ready(cp)
    cp.allocation["owned"] = True
    cp.preferences({"continuous": True})
    cp.couple("rediscover")
    assert not cp.renewal and cp.allocation
    cp.absent_since = time.time() - 90
    cp.couple("rediscover")
    assert cp.renewal
    cp._client.sessions = [{"name":"other","endpoint":"unrelated"}]
    cp._recover()
    assert cp.renewal["phase"] == "reconcile"
    cp.stop()
    assert not cp.renewal and not cp.renew_path.exists()
    assert not cp._client.stopped
