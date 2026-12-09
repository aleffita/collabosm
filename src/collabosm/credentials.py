"""Public tunnel credentials: hashes at rest and one-time secret disclosure."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import time
import uuid
from pathlib import Path
from typing import Any


def new_key(label: str, expires_at: float | None = None) -> tuple[dict[str, Any], str]:
    token = "sk-public-" + secrets.token_urlsafe(32)
    return {
        "id": uuid.uuid4().hex, "label": label[:80], "prefix": token[:18],
        "sha256": hashlib.sha256(token.encode()).hexdigest(), "created_at": time.time(),
        "expires_at": expires_at, "revoked_at": None,
    }, token


def accepts(manifest: dict[str, Any], token: str, now: float | None = None) -> bool:
    now = time.time() if now is None else now
    digest = hashlib.sha256(token.encode()).hexdigest()
    return any(
        hmac.compare_digest(row.get("sha256", ""), digest)
        and not row.get("revoked_at")
        and (row.get("expires_at") is None or row["expires_at"] > now)
        for row in manifest.get("keys", [])
    )


def atomic_manifest(path: Path, data: dict[str, Any]) -> None:
    temp = path.with_suffix(".tmp")
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        json.dump(data, out)
        out.flush()
        os.fsync(out.fileno())
    os.replace(temp, path)


def rotate(path: Path) -> tuple[dict[str, Any], str]:
    row, secret = new_key("Automatic tunnel key")
    data = {"generation": uuid.uuid4().hex, "created_at": time.time(), "keys": [row]}
    atomic_manifest(path, data)
    return data, secret
