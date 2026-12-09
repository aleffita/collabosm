"""Durable, non-secret allocation identity and operation events."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

EVENT_MARK = "COLLABOSM_EVENT "


def save_allocation(state_dir: Path, reference: dict[str, Any]) -> None:
    """The worker persists identity before upload, even if its parent exits."""
    state_dir.mkdir(parents=True, exist_ok=True)
    dest = state_dir / "allocation.json"
    temp = dest.with_suffix(f".{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("x", encoding="utf-8") as out:
            if os.name != "nt":
                os.chmod(temp, 0o600)
            json.dump(reference, out)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp, dest)
    finally:
        temp.unlink(missing_ok=True)


def load_allocation(state_dir: Path) -> dict[str, Any] | None:
    path = state_dir / "allocation.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data.get("session") or not data.get("endpoint"):
        raise ValueError("allocation.json has no unambiguous CLI identity")
    return data


class ControllerLease:
    """One production WSL controller owns a state directory; MCP uses its API."""

    def __init__(self, state_dir: Path) -> None:
        import fcntl

        state_dir.mkdir(parents=True, exist_ok=True)
        self.file = (state_dir / 'controller.lock').open('a+')
        try:
            fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.file.close()
            raise RuntimeError('This state directory already has an active controller; connect to its API/MCP') from None
        self.file.seek(0)
        self.file.truncate()
        self.file.write(json.dumps({'pid': os.getpid(), 'started_at': time.time()}))
        self.file.flush()

    def close(self) -> None:
        self.file.close()


class OperationJournal:
    def __init__(self, state_dir: Path) -> None:
        state_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(state_dir / "operations.sqlite3", check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, operation TEXT, at REAL, kind TEXT, payload TEXT)"
        )
        self.db.commit()

    def record(self, operation: str, kind: str, **payload: Any) -> None:
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO events(operation,at,kind,payload) VALUES(?,?,?,?)",
                (operation, time.time(), kind, json.dumps(payload)),
            )

    def recent(self, limit: int = 30) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.db.execute(
                "SELECT operation,at,kind,payload FROM events ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(operation=o, at=t, kind=k, **json.loads(p)) for o, t, k, p in reversed(rows)]

    def owns_endpoint(self, endpoint: str) -> bool:
        with self.lock:
            rows = self.db.execute("SELECT payload FROM events WHERE kind='allocation'").fetchall()
        return any((row := json.loads(payload)).get("endpoint") == endpoint and row.get("created") for (payload,) in rows)
