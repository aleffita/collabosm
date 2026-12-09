"""Tests for the compute-unit LedgerStore."""

from __future__ import annotations

import json
from pathlib import Path

from collabosm.ledger import STALE_GRACE_S, LedgerStore


def test_open_and_close_session_bills_accurately(tmp_path: Path) -> None:
    now = [1000.0]
    store = LedgerStore(tmp_path, budget_cu=200.0, clock=lambda: now[0])
    store.open_session("l4-24g/qwen38-fn-orca", cu_per_hour=1.96)
    assert store.has_open

    now[0] = 4600.0  # +1 hour
    cu = store.close_session("manual")
    assert round(cu, 2) == 1.96
    assert not store.has_open
    assert store.summary()["cu_used"] == 1.96


def test_observed_rate_is_integrated_without_repricing_earlier_hours(tmp_path: Path) -> None:
    now = [0.0]
    store = LedgerStore(tmp_path, clock=lambda: now[0])
    store.open_session("profile", 2.0)
    now[0] = 3600
    store.observe_rate(3.0)
    now[0] = 7200
    assert store.close_session("confirmed_absent") == 5.0
    assert store.recent_entries()[0]["cost_kind"] == "integrated_observations"
    assert not store.has_open
    assert store.summary()["cu_used"] == 5.0
    assert store.summary()["cu_left"] == 195.0
    assert len(store.recent_entries()) == 1

    # Persisted cleanly across reload
    reloaded = LedgerStore(tmp_path, budget_cu=200.0, clock=lambda: now[0])
    assert not reloaded.stale
    assert reloaded.summary()["cu_used"] == 5.0


def test_stale_session_caps_billing_at_grace_window(tmp_path: Path) -> None:
    (tmp_path / "ledger.json").write_text(
        json.dumps(
            {
                "closed_cu": 0.0,
                "entries": [],
                "open": {"start": 1000.0, "seen": 1000.0, "recipe": "r1", "cu_per_hour": 6.0},
            }
        ),
        encoding="utf-8",
    )
    # Two days later
    now = 1000.0 + 48 * 3600.0
    store = LedgerStore(tmp_path, budget_cu=200.0, clock=lambda: now)
    assert store.stale
    cu = store.close_session("stale")
    expected = (STALE_GRACE_S / 3600.0) * 6.0
    assert round(cu, 2) == round(expected, 2)


def test_corrupt_ledger_is_backed_up_and_recovered(tmp_path: Path) -> None:
    (tmp_path / "ledger.json").write_text("{not valid json", encoding="utf-8")
    logs: list[str] = []
    store = LedgerStore(tmp_path, log=logs.append, clock=lambda: 12345.0)
    assert not store.has_open
    assert any("could not be read" in msg for msg in logs)
    assert (tmp_path / "ledger.json.corrupt-12345").exists()
