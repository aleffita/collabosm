"""Tests for idempotent CU audit ledger."""

from __future__ import annotations

from pathlib import Path

from collabosm.audit import CUAuditTracker


def test_cu_audit_tracker_is_idempotent(tmp_path: Path) -> None:
    tracker = CUAuditTracker(tmp_path / "cu_audit.json")
    c1 = tracker.init_campaign("e2e-2026-12-01", initial_cu=631.22, budget_limit_cu=40.0)
    assert c1["initial_cu"] == 631.22
    assert c1["min_balance_floor_cu"] == 591.22

    # Re-initializing with a different number must preserve the original initial_cu
    c2 = tracker.init_campaign("e2e-2026-12-01", initial_cu=620.0, budget_limit_cu=40.0)
    assert c2["initial_cu"] == 631.22

    # Repeated upsert on same run_id updates in place instead of duplicating
    tracker.upsert_run(
        "e2e-2026-12-01",
        "l4-orca-614k",
        recipe_id="l4/qwen38-fn-orca",
        gpu="L4",
        context=614224,
        status="running",
        cu_before=631.22,
    )
    snap = tracker.upsert_run(
        "e2e-2026-12-01",
        "l4-orca-614k",
        recipe_id="l4/qwen38-fn-orca",
        gpu="L4",
        context=614224,
        status="passed",
        cu_before=631.22,
        cu_after=630.32,
        duration_s=1800.0,
        checks={"chat": True, "vision": True},
    )
    assert list(snap["runs"].keys()) == ["l4-orca-614k"]
    assert snap["runs"]["l4-orca-614k"]["cu_delta"] == 0.9
    assert snap["cu_consumed_total"] == 0.9
    assert snap["budget_remaining_cu"] == 39.1
    assert tracker.remaining_budget("e2e-2026-12-01", 630.32) == 39.1
