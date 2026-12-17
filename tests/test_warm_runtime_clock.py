"""The lifetime of the assignment includes loading and controller restarts."""

import time

import pytest

from collabosm.ledger import LedgerStore
from collabosm.lifecycle import OperationJournal


@pytest.mark.parametrize("source", ["server_uptime", "adoption"])
def test_short_server_uptime_does_not_cut_the_current_vm(tmp_path, source):
    now = [1000.0]
    original = LedgerStore(tmp_path, clock=lambda: now[0])
    original.open_session("r", 2)
    original.set_endpoint("same")
    now[0] += 1500
    original.observe_rate(3)
    original.touch_seen()
    now[0] += 60
    live = LedgerStore(tmp_path, clock=lambda: now[0])
    live.adopt_or_refresh(recipe_id="r", cu_per_hour=3, age_s=12, source=source, endpoint="same")
    assert live.open_entry["start"] == 1000
    assert not live.recent_entries()
    assert not live.stale
    assert live.summary()["cu_used"] == round((2 * 1500 + 3 * 60) / 3600, 3)


@pytest.mark.parametrize("source,endpoint", [("vm_uptime", "same"), ("server_uptime", "other")])
def test_detect_new_machine_or_different_endpoint_before_mutation(tmp_path, source, endpoint):
    now = [1000.0]
    original = LedgerStore(tmp_path, clock=lambda: now[0])
    original.open_session("r", 2)
    original.set_endpoint("same")
    now[0] += 1600
    live = LedgerStore(tmp_path, clock=lambda: now[0])
    live.set_endpoint(endpoint)
    assert live.open_entry["endpoint"] == "same"
    live.adopt_or_refresh(recipe_id="r", cu_per_hour=3, age_s=12, source=source, endpoint=endpoint)
    assert live.recent_entries()[0]["reason"] == "stale"
    assert live.open_entry["start"] == now[0]
    assert live.open_entry["endpoint"] == endpoint


def test_recovery_respects_release_and_replacement_barriers(tmp_path):
    journal = OperationJournal(tmp_path)
    receipt = dict(session="s", endpoint="e")
    journal.record("a", "allocation", **receipt, created=True)
    start = journal.recent()[0]["at"]
    journal.record("b", "allocation", **receipt, created=False)
    assert journal.allocation_started_at("s", "e") == start
    assert journal.allocation_started_at("another", "e") is None
    journal.record("b", "allocation_released")
    journal.record("c", "allocation", **receipt, created=False)
    assert journal.allocation_started_at("s", "e") is None
    journal.record("d", "allocation", **receipt, created=True)
    journal.record("e", "allocation", session="s", endpoint="new", created=True)
    assert journal.allocation_started_at("s", "e") is None


def test_old_split_ledger_recovers_guard_without_rebilling(make_control, monkeypatch):
    cp = make_control()
    before = time.time() - 3601
    cp.session, cp.known_endpoint = "session", "endpoint"
    with monkeypatch.context() as m:
        m.setattr(time, "time", lambda: before)
        cp.journal.record("first", "allocation", session=cp.session, endpoint=cp.known_endpoint, created=True)
    cp.ledger.data["closed_cu"] = 2.7
    cp.ledger.open_session("r", 2.73)
    cp.ledger.set_endpoint(cp.known_endpoint)
    cp._ensure_charge({"name": cp.session, "hardware": "L4"}, {"uptime_s": 8})
    assert cp.charge_started == before
    assert cp._cu_totals()["session_hours"] >= 1
    assert cp.ledger.summary()["session_hours"] < 0.01
    assert cp.ledger.summary()["cu_used"] == pytest.approx(2.7, abs=0.01)
