"""Idempotent Compute-Unit (CU) audit ledger for budgeted GPU verification campaigns."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from collabosm.config import default_state_dir


class CUAuditTracker:
    """Persistent, idempotent CU consumption tracker stored at ~/.collabosm/cu_audit.json."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else (default_state_dir() / "cu_audit.json")

    def load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"schema_version": 1, "campaigns": {}}
        data = json.loads(self.path.read_text(encoding="utf-8"))
        data.setdefault("schema_version", 1)
        data.setdefault("campaigns", {})
        return data

    def save(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    def init_campaign(
        self,
        campaign_id: str,
        *,
        initial_cu: float,
        budget_limit_cu: float,
        note: str = "",
    ) -> dict[str, Any]:
        """Idempotently initialize a campaign; preserves original initial_cu if already recorded."""
        data = self.load()
        campaigns = data["campaigns"]
        if campaign_id not in campaigns:
            campaigns[campaign_id] = {
                "campaign_id": campaign_id,
                "started_at": int(time.time()),
                "initial_cu": round(float(initial_cu), 6),
                "latest_cu": round(float(initial_cu), 6),
                "budget_limit_cu": round(float(budget_limit_cu), 4),
                "min_balance_floor_cu": round(float(initial_cu) - float(budget_limit_cu), 6),
                "cu_consumed_total": 0.0,
                "budget_remaining_cu": round(float(budget_limit_cu), 4),
                "note": note,
                "runs": {},
                "updated_at": int(time.time()),
            }
            self.save(data)
        return dict(campaigns[campaign_id])

    def upsert_run(
        self,
        campaign_id: str,
        run_id: str,
        *,
        recipe_id: str,
        gpu: str,
        context: int,
        status: str,
        cu_before: float | None = None,
        cu_after: float | None = None,
        duration_s: float | None = None,
        metrics: dict[str, Any] | None = None,
        checks: dict[str, Any] | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """Idempotently record or update a run by `run_id` without duplicating entries."""
        data = self.load()
        camp = data["campaigns"][campaign_id]
        runs = camp.setdefault("runs", {})
        prev = dict(runs.get(run_id) or {})

        now = int(time.time())
        eff_before = float(prev.get("cu_before") if prev.get("cu_before") is not None else (cu_before or 0.0))
        eff_after = float(cu_after) if cu_after is not None else prev.get("cu_after")
        delta = round(max(0.0, eff_before - float(eff_after)), 4) if eff_after is not None else prev.get("cu_delta")

        merged_metrics = dict(prev.get("metrics") or {})
        if metrics:
            merged_metrics.update(metrics)
        merged_checks = dict(prev.get("checks") or {})
        if checks:
            merged_checks.update(checks)

        runs[run_id] = {
            "run_id": run_id,
            "recipe_id": recipe_id,
            "gpu": gpu,
            "context": context,
            "status": status,
            "started_at": prev.get("started_at") or now,
            "updated_at": now,
            "cu_before": round(eff_before, 6) if cu_before is not None or prev.get("cu_before") is not None else None,
            "cu_after": round(float(eff_after), 6) if eff_after is not None else None,
            "cu_delta": delta,
            "duration_s": round(float(duration_s), 1) if duration_s is not None else prev.get("duration_s"),
            "metrics": merged_metrics,
            "checks": merged_checks,
            "notes": notes or prev.get("notes") or "",
        }

        if eff_after is not None:
            camp["latest_cu"] = round(float(eff_after), 6)
        consumed = max(0.0, float(camp["initial_cu"]) - float(camp["latest_cu"]))
        camp["cu_consumed_total"] = round(consumed, 4)
        camp["budget_remaining_cu"] = round(float(camp["budget_limit_cu"]) - consumed, 4)
        camp["updated_at"] = now
        self.save(data)
        return dict(camp)

    def remaining_budget(self, campaign_id: str, current_cu: float) -> float:
        data = self.load()
        camp = data["campaigns"][campaign_id]
        consumed = max(0.0, float(camp["initial_cu"]) - float(current_cu))
        return round(float(camp["budget_limit_cu"]) - consumed, 4)
