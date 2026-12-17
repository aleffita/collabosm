"""Compute-unit billing ledger with atomic persistence and stale/adopted session accounting."""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

# Unattended VMs are reclaimed within ~25 min, but Colab's documented idle ceiling is ~90 min.
STALE_GRACE_S = 90 * 60


class LedgerStore:
    """Thread-safe compute-unit session ledger stored at ~/.collabosm/ledger.json."""

    def __init__(
        self,
        state_dir: Path,
        *,
        budget_cu: float = 200.0,
        persist: bool = True,
        log: Callable[[str], None] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.path = self.state_dir / "ledger.json"
        self.budget_cu = float(budget_cu)
        self.persist = persist
        self._log = log or (lambda _line: None)
        self._clock = clock
        self._lock = threading.RLock()
        self.data = self._load()
        self.stale = bool(self.data.get("open"))

    def _empty(self) -> dict[str, Any]:
        return {"closed_cu": 0.0, "entries": [], "open": None}

    def _load(self) -> dict[str, Any]:
        if not self.persist or not self.path.exists():
            return self._empty()
        try:
            led = json.loads(self.path.read_text(encoding="utf-8"))
            led.setdefault("closed_cu", 0.0)
            led.setdefault("entries", [])
            led.setdefault("open", None)
            return led
        except Exception as exc:
            kept = self.path.with_name(f"{self.path.name}.corrupt-{int(self._clock())}")
            try:
                os.replace(self.path, kept)
            except OSError:
                kept = self.path
            self._log(
                f"!! ledger.json could not be read ({exc!r}); kept as {kept} -- "
                "check `collabosm sessions` for a box that may still be billing"
            )
            return self._empty()

    def save(self) -> None:
        if not self.persist:
            return
        with self._lock:
            try:
                self.state_dir.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
                os.replace(tmp, self.path)
            except OSError as exc:
                self._log(f"!! ledger write failed: {exc!r}")

    @property
    def open_entry(self) -> dict[str, Any] | None:
        with self._lock:
            op = self.data.get("open")
            return dict(op) if isinstance(op, dict) else None

    @property
    def has_open(self) -> bool:
        with self._lock:
            return self.data.get("open") is not None

    def recent_entries(self, limit: int = 12) -> list[dict[str, Any]]:
        with self._lock:
            return list((self.data.get("entries") or [])[-limit:])

    def billed_until(self, op: dict[str, Any]) -> float:
        now = self._clock()
        if self.stale:
            return min(now, float(op.get("seen", op["start"])) + STALE_GRACE_S)
        return now

    @staticmethod
    def cost_until(op: dict[str, Any], end: float) -> float:
        return float(op.get("accrued_cu", 0.0)) + max(0.0, end - float(op.get("rate_since", op["start"]))) / 3600 * float(op.get("cu_per_hour") or 0)

    def observe_rate(self, rate: float, source: str = "colab_account_single_assignment") -> None:
        with self._lock:
            op = self.data.get("open")
            if op is None or rate < 0:
                return
            now = self._clock()
            if op["cu_per_hour"] is None:
                # The first attributable sample estimates elapsed time from allocation.
                op["cu_per_hour"] = float(rate)
            op["accrued_cu"] = self.cost_until(op, now)
            op["rate_since"] = now
            op["cu_per_hour"] = float(rate)
            op.setdefault("rate_samples", []).append({"at": now, "cu_per_hour": rate, "source": source})
            op["rate_samples"] = op["rate_samples"][-200:]
        self.save()

    def open_session(self, recipe_id: str, cu_per_hour: float | None) -> None:
        with self._lock:
            if self.data.get("open") and not self.stale:
                return
            now = self._clock()
            self.data["open"] = {
                "start": now,
                "seen": now,
                "recipe": recipe_id,
                "cu_per_hour": cu_per_hour,
            }
        self.save()

    def touch_seen(self, min_interval_s: float = 60.0) -> None:
        changed = False
        with self._lock:
            op = self.data.get("open")
            now = self._clock()
            if op and not self.stale and now - float(op.get("seen", 0)) > min_interval_s:
                op["seen"] = now
                changed = True
        if changed:
            self.save()

    def set_endpoint(self, endpoint: str) -> None:
        changed = False
        with self._lock:
            op = self.data.get("open")
            # Keep the original identity until stale reconciliation compares it.
            if op is not None and not self.stale and op.get("endpoint") != endpoint:
                op["endpoint"] = endpoint
                changed = True
        if changed:
            self.save()

    def close_session(self, reason: str) -> float:
        with self._lock:
            op = self.data.get("open")
            if not op:
                return 0.0
            end = self.billed_until(op)
            hours = max(0.0, end - float(op["start"])) / 3600.0
            cu = self.cost_until(op, end)
            self.data["closed_cu"] = round(float(self.data.get("closed_cu", 0.0)) + cu, 4)
            entry: dict[str, Any] = {
                "start": op["start"],
                "end": end,
                "minutes": round(hours * 60.0, 1),
                "cu": round(cu, 3) if op["cu_per_hour"] is not None else None,
                "recipe": op["recipe"],
                "cu_per_hour": op["cu_per_hour"],
                "reason": reason,
            }
            if op.get("adopted"):
                entry["adopted"] = True
                entry["start_from"] = op.get("start_from")
            entry["rate_samples"] = op.get("rate_samples", [])
            entry["cost_kind"] = (
                "integrated_observations" if entry["rate_samples"]
                else "seed_estimate" if op["cu_per_hour"] is not None
                else "unknown"
            )
            self.data["entries"].append(entry)
            self.data["entries"] = self.data["entries"][-200:]
            self.data["open"] = None
            self.stale = False
        self.save()
        return cu

    def adopt_or_refresh(
        self,
        *,
        recipe_id: str,
        cu_per_hour: float | None,
        age_s: float,
        source: str,
        endpoint: str | None,
    ) -> None:
        now = self._clock()
        previous_vm = False
        with self._lock:
            op = self.data.get("open")
            previous_vm = bool(
                op
                and self.stale
                and (
                    (endpoint and op.get("endpoint") and op["endpoint"] != endpoint)
                    # A new server can have started long after its VM was allocated.
                    or (source == "vm_uptime" and age_s and float(op["start"]) < now - age_s - 600)
                    or now - float(op.get("seen", op["start"])) > STALE_GRACE_S
                )
            )
        if previous_vm:
            self.close_session("stale")
        with self._lock:
            entries = self.data.get("entries") or []
            floor = max((float(e.get("end") or 0) for e in entries[-5:]), default=0.0)
            start = max(now - age_s, floor)
            op = self.data.get("open")
            if op:
                self.stale = False
                op["seen"] = now
                if endpoint and not op.get("endpoint"):
                    op["endpoint"] = endpoint
                if (
                    op.get("adopted")
                    and op.get("start_from") in ("adoption", "server_uptime")
                    and age_s
                    and start < float(op["start"])
                    and source != op.get("start_from")
                ):
                    op["start"] = start
                    op["start_from"] = source
            else:
                self.data["open"] = {
                    "start": start,
                    "seen": now,
                    "recipe": recipe_id,
                    "cu_per_hour": cu_per_hour,
                    "adopted": True,
                    "start_from": source if start == now - age_s else "last_entry",
                    "endpoint": endpoint,
                }
        self.save()

    def summary(self) -> dict[str, float]:
        with self._lock:
            op = self.data.get("open")
            used = float(self.data.get("closed_cu", 0.0))
            hours = 0.0
            if op:
                hours = max(0.0, self.billed_until(op) - float(op["start"])) / 3600.0
                used += self.cost_until(op, self.billed_until(op))
            return {
                "cu_used": round(used, 3),
                "cu_left": round(max(0.0, self.budget_cu - used), 2),
                "session_hours": round(hours, 3),
            }
