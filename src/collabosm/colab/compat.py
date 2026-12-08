"""Compatibility helpers for google-colab-cli (Windows termios, 0.6/0.7 records, HF token)."""

from __future__ import annotations

import os
import sys
import types
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any


def ensure_termios_compat() -> None:
    """Allow importing colab_cli on Windows where termios/tty are unavailable, and default to Public API."""
    os.environ.setdefault("COLAB_CLI_PUBLIC_API", "1")
    try:
        import termios  # noqa: F401
    except ImportError:
        for name in ("termios", "tty"):
            sys.modules[name] = types.ModuleType(name)


def _model_field_names(session_state_cls: Any) -> set[str]:
    names = getattr(session_state_cls, "model_fields", None) or getattr(
        session_state_cls, "__fields__", None
    )
    return set(names or ())


def extra_session_fields(session_state_cls: Any, assignment: Any) -> dict[str, Any]:
    """Extract token expiry and machine shape for google-colab-cli 0.7+ SessionState."""
    have = _model_field_names(session_state_cls)
    out: dict[str, Any] = {}
    info = getattr(assignment, "runtime_proxy_info", None)
    if "token_expires_at" in have and info is not None:
        if hasattr(info, "expires_at"):
            out["token_expires_at"] = info.expires_at()
        elif getattr(info, "token_expires_in_seconds", None):
            out["token_expires_at"] = datetime.now(UTC) + timedelta(
                seconds=int(info.token_expires_in_seconds)
            )
    shape = getattr(getattr(assignment, "machine_shape", None), "name", None)
    if "machine_shape" in have and shape:
        out["machine_shape"] = shape
    return out


def legacy_keep_alive(client: Any, endpoint: str) -> bool:
    """Invoke 0.6 keep_alive_assignment if present; 0.7+ relies on kernel heartbeats."""
    ping = getattr(client, "keep_alive_assignment", None)
    if ping is None:
        return False
    ping(endpoint)
    return True


def hf_token() -> tuple[str | None, str]:
    """Read local Hugging Face token without ever logging or returning its path."""
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        v = (os.environ.get(var) or "").strip()
        if v:
            return v, "environment"
    home = (os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface")).strip()
    path = Path(home) / "token"
    try:
        v = path.read_text(encoding="utf-8").strip()
        return (v, "local login") if v else (None, "the local token file is empty")
    except OSError:
        return None, "no local Hugging Face login (run `hf auth login`, or set HF_TOKEN)"


def hf_token_present() -> bool:
    tok, _ = hf_token()
    return bool(tok)
