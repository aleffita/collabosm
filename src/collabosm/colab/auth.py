"""Google Colab OAuth authentication manager using the uv-managed google-colab-cli."""

from __future__ import annotations

import base64
import contextlib
import importlib.metadata
import importlib.resources
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
from collections.abc import Callable
from pathlib import Path
from typing import Any

from collabosm.colab.compat import ensure_termios_compat

NEEDED_SCOPES = (
    "https://www.googleapis.com/auth/colaboratory",
    "https://www.googleapis.com/auth/userinfo.email",
)
TOKENINFO_URL = "https://oauth2.googleapis.com/tokeninfo"
REVOKE_URL = "https://oauth2.googleapis.com/revoke"
DONE_PAGE = "Colab is connected to collabosm. You can close this tab.\n"
LOGIN_TIMEOUT_S = 300
NO_WINDOW = {"creationflags": 0x08000000} if os.name == "nt" else {}

TOKEN_STAGE = {
    "none": "signed_out",
    "ok": "connected",
    "unverified": "connected",
    "expired": "expired",
    "invalid": "expired",
    "scopes": "expired",
}


def colab_cli_version() -> str | None:
    try:
        return importlib.metadata.version("google-colab-cli")
    except Exception:
        return None


def _client_config() -> dict[str, Any]:
    override = Path.home() / ".colab-cli-oauth-config.json"
    if override.exists():
        return json.loads(override.read_text(encoding="utf-8"))
    return json.loads(importlib.resources.files("colab_cli").joinpath("oauth_config.json").read_text())


def _tokeninfo(access_token: str) -> dict[str, Any]:
    url = TOKENINFO_URL + "?" + urllib.parse.urlencode({"access_token": access_token})
    with urllib.request.urlopen(url, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _email_of(id_token: str) -> str | None:
    try:
        part = id_token.split(".")[1]
        padded = part + "=" * (-len(part) % 4)
        return json.loads(base64.urlsafe_b64decode(padded)).get("email")
    except Exception:
        return None


def _save_token(text: str, path: str) -> None:
    folder = os.path.dirname(path)
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".token-", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        if os.name != "nt":
            os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except Exception:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        raise


def _why(exc: Exception) -> str:
    text = f"{type(exc).__name__}: {exc}"
    for known in ("access_denied", "invalid_grant", "invalid_scope", "redirect_uri_mismatch"):
        if known in text:
            return known
    if "Timed out" in text or "WSGITimeoutError" in text:
        return "timeout"
    return text.replace("\n", " ")[:200]


def _load_creds(auth_mod: Any, creds_cls: Any) -> Any | None:
    """Load saved OAuth credentials from colab-cli 0.8+ keyring or 0.7 file."""
    if hasattr(auth_mod, "_get_token_from_keyring"):
        raw = auth_mod._get_token_from_keyring()
        if raw:
            return creds_cls.from_authorized_user_info(json.loads(raw))
    path = getattr(auth_mod, "TOKEN_CONFIG_PATH", None) or getattr(auth_mod, "LEGACY_TOKEN_PATH", None)
    if path and os.path.exists(path):
        return creds_cls.from_authorized_user_file(path)
    return None


def _save_creds(auth_mod: Any, creds_json: str) -> None:
    """Persist OAuth credentials via colab-cli 0.8+ keyring or 0.7 file."""
    if hasattr(auth_mod, "_save_token_to_keyring"):
        auth_mod._save_token_to_keyring(creds_json)
        return
    _save_token(creds_json, auth_mod.TOKEN_CONFIG_PATH)


def auth_status() -> dict[str, Any]:
    """Inspect and refresh (in-memory) the saved Google Colab OAuth credentials."""
    ensure_termios_compat()
    from colab_cli import auth
    from google.auth import exceptions as gexc
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    out: dict[str, Any] = {"version": colab_cli_version(), "token": "none", "account": None}
    try:
        creds = _load_creds(auth, Credentials)
    except Exception as exc:
        out.update(token="invalid", error=type(exc).__name__)
        return out
    if creds is None:
        return out
    if not creds.refresh_token:
        out.update(token="invalid", error="no refresh token")
        return out
    try:
        creds.refresh(Request())
    except gexc.RefreshError as exc:
        out.update(token="expired", error=_why(exc))
        return out
    except Exception as exc:
        out.update(token="unverified", error=_why(exc))
        return out
    try:
        info = _tokeninfo(creds.token)
    except Exception as exc:
        out.update(token="unverified", error=_why(exc))
        return out
    granted = set((info.get("scope") or "").split())
    missing = [s for s in NEEDED_SCOPES if s not in granted]
    out["account"] = info.get("email")
    if missing:
        out.update(token="scopes", error=" ".join(s.rsplit("/", 1)[-1] for s in missing))
    else:
        out["token"] = "ok"
    return out


def run_oauth_login(port: int = 0, timeout: int = LOGIN_TIMEOUT_S) -> int:
    """Run loopback OAuth login (invoked as a cancellable helper subprocess)."""
    ensure_termios_compat()
    from colab_cli import auth
    from google_auth_oauthlib.flow import InstalledAppFlow

    flow = InstalledAppFlow.from_client_config(_client_config(), auth.PUBLIC_SCOPES)
    try:
        creds = flow.run_local_server(
            host="localhost",
            bind_addr="127.0.0.1",
            port=port,
            open_browser=False,
            authorization_prompt_message="AUTH_URL {url}",
            success_message=DONE_PAGE,
            timeout_seconds=timeout,
            prompt="consent",
            access_type="offline",
        )
    except Exception as exc:
        print(f"AUTH_ERROR {_why(exc)}", flush=True)
        return 1
    if not creds or not creds.refresh_token:
        print("AUTH_ERROR no refresh token was issued", flush=True)
        return 1
    try:
        _save_creds(auth, creds.to_json())
    except Exception as exc:
        print(f"AUTH_ERROR could not save the token: {_why(exc)}", flush=True)
        return 1
    email = _email_of(getattr(creds, "id_token", None) or "")
    if not email:
        try:
            email = _tokeninfo(creds.token).get("email")
        except Exception:
            email = None
    print(f"AUTH_OK {email or '?'}", flush=True)
    return 0


def auth_logout() -> tuple[bool, str]:
    """Revoke and delete the local Google Colab OAuth token."""
    ensure_termios_compat()
    from colab_cli import auth
    from google.oauth2.credentials import Credentials

    revoked = False
    try:
        creds = _load_creds(auth, Credentials)
        token = (creds.refresh_token or creds.token) if creds else None
        if token:
            req = urllib.request.Request(
                REVOKE_URL,
                data=urllib.parse.urlencode({"token": token}).encode(),
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                revoked = 200 <= resp.status < 300
    except Exception:
        revoked = False
    try:
        if hasattr(auth, "clear_oauth_token"):
            auth.clear_oauth_token()
        else:
            path = getattr(auth, "TOKEN_CONFIG_PATH", None)
            if path and os.path.exists(path):
                os.remove(path)
    except OSError as exc:
        return False, _why(exc)
    return True, "ok" if revoked else "ok revoke_failed"


class ColabAuth:
    """Stateful Colab authentication controller for the Control Plane."""

    def __init__(
        self,
        *,
        log: Callable[[str], None] | None = None,
        on_connected: Callable[[], None] | None = None,
    ) -> None:
        self._log = log or (lambda _line: None)
        self.on_connected = on_connected
        self._lock = threading.RLock()
        self._settled = threading.Event()
        self._proc: subprocess.Popen[str] | None = None
        self._cancelled = False
        self._before_auth = "signed_out"
        self._state: dict[str, Any] = {
            "stage": "checking",
            "where": "uv",
            "version": colab_cli_version(),
            "account": None,
            "verified": None,
            "auth_url": None,
            "error": None,
            "log": [],
            "checked_at": None,
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            snap = dict(self._state)
            snap["log"] = list(self._state["log"])
            return snap

    def stage(self) -> str:
        with self._lock:
            return str(self._state["stage"])

    def ready(self) -> bool:
        return self.stage() == "connected"

    def settled(self, timeout: float = 15.0) -> dict[str, Any]:
        self._settled.wait(timeout)
        return self.snapshot()

    def _set(self, **kw: Any) -> None:
        with self._lock:
            self._state.update(kw)
            if self._state["stage"] != "checking":
                self._settled.set()

    def probe(self) -> dict[str, Any]:
        with self._lock:
            if self._state["stage"] == "authorizing":
                return self.snapshot()
        now = time.time()
        try:
            info = auth_status()
        except ImportError as exc:
            self._set(
                stage="missing",
                where=None,
                version=None,
                account=None,
                verified=None,
                auth_url=None,
                checked_at=now,
                error={"k": "broken", "a": {"why": str(exc)[:160]}},
            )
            return self.snapshot()
        except Exception as exc:
            self._set(
                stage="signed_out",
                where="uv",
                version=colab_cli_version(),
                account=None,
                verified=None,
                auth_url=None,
                checked_at=now,
                error={"k": "unverified", "a": {"why": str(exc)[:160]}},
            )
            return self.snapshot()

        token = info.get("token")
        stage = TOKEN_STAGE.get(str(token), "signed_out")
        err = None
        if stage == "expired":
            err = {"k": "expired", "a": {"why": info.get("error") or token}}
        elif token != "ok" and stage == "connected":
            err = {"k": "unverified", "a": {"why": info.get("error") or "unverified"}}

        self._set(
            stage=stage,
            where="uv",
            version=info.get("version"),
            account=info.get("account"),
            verified=(token == "ok") if stage == "connected" else None,
            auth_url=None,
            checked_at=now,
            error=err,
        )
        return self.snapshot()

    def check(self) -> dict[str, Any]:
        with self._lock:
            stage = self._state["stage"]
            if stage == "authorizing":
                return {"ok": False, "code": "colab_busy", "stage": stage}
        threading.Thread(target=self._after_change, daemon=True).start()
        return {"ok": True, "code": "colab_checking"}

    def install(self) -> dict[str, Any]:
        """google-colab-cli is a declared uv dependency; re-probe immediately."""
        return self.check()

    def _after_change(self) -> None:
        with self._lock:
            was = self._state["stage"]
            self._state["stage"] = "checking"
        snap = self.probe()
        if snap["stage"] == "connected" and was != "connected" and self.on_connected:
            try:
                self.on_connected()
            except Exception as exc:
                self._log(f"!! [colab] after connecting: {exc!r}")

    def connect(self) -> dict[str, Any]:
        with self._lock:
            stage = self._state["stage"]
            if stage == "authorizing":
                return {"ok": True, "code": "colab_authorizing"}
            if stage not in ("signed_out", "expired"):
                return {"ok": False, "code": "colab_busy", "stage": stage}
            self._cancelled = False
            self._before_auth = stage
            self._state.update(stage="authorizing", auth_url=None, error=None)
        threading.Thread(target=self._login_worker, daemon=True).start()
        return {"ok": True, "code": "colab_authorizing"}

    def _login_worker(self) -> None:
        argv = [
            sys.executable,
            "-u",
            "-m",
            "collabosm.colab.auth",
            "login",
            "--timeout",
            str(LOGIN_TIMEOUT_S),
        ]
        try:
            proc = subprocess.Popen(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                **NO_WINDOW,
            )
        except Exception as exc:
            self._set(stage=self._before_auth, error={"k": "auth", "a": {"why": repr(exc)[:160]}})
            return

        with self._lock:
            self._proc = proc
            cancelled = self._cancelled
        if cancelled:
            self._terminate(proc)

        ok: str | None = None
        why: str | None = None
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.strip()
            if line.startswith("AUTH_URL "):
                url = line[len("AUTH_URL ") :].strip()
                with self._lock:
                    if self._cancelled:
                        continue
                self._set(auth_url=url)
                self._log("[colab] waiting for Google sign-in in the browser")
                try:
                    webbrowser.open(url, new=2)
                except Exception as exc:
                    self._log(f"!! [colab] could not open browser ({exc!r}) -- open the link in UI")
            elif line.startswith("AUTH_OK"):
                ok = line[len("AUTH_OK") :].strip() or "?"
            elif line.startswith("AUTH_ERROR"):
                why = line[len("AUTH_ERROR") :].strip()

        proc.wait()
        with self._lock:
            self._proc = None
            cancelled = self._cancelled
        if cancelled:
            self._set(stage=self._before_auth, auth_url=None, error=None)
            return
        if ok:
            self._log(f"[colab] signed in as {ok}")
            self._set(auth_url=None)
            self._after_change()
            return
        reason = why or f"exit {proc.returncode}"
        self._log(f"!! [colab] sign-in did not complete: {reason}")
        self._set(stage=self._before_auth, auth_url=None, error={"k": "auth", "a": {"why": reason}})

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            if self._state["stage"] != "authorizing":
                return {"ok": True, "code": "colab_cancelled"}
            self._cancelled = True
            proc = self._proc
        if proc is not None:
            self._terminate(proc)
        return {"ok": True, "code": "colab_cancelled"}

    @staticmethod
    def _terminate(proc: subprocess.Popen[str]) -> None:
        if proc.poll() is None:
            with contextlib.suppress(Exception):
                proc.terminate()

    def disconnect(self) -> dict[str, Any]:
        with self._lock:
            stage = self._state["stage"]
            if stage not in ("connected", "expired"):
                return {"ok": False, "code": "colab_busy", "stage": stage}
            self._state["stage"] = "checking"
        threading.Thread(target=self._logout_worker, daemon=True).start()
        return {"ok": True, "code": "colab_disconnected"}

    def _logout_worker(self) -> None:
        ok, detail = auth_logout()
        if ok:
            suffix = " (Google did not confirm revoke)" if "revoke_failed" in detail else ""
            self._log(f"[colab] signed out{suffix}")
        else:
            self._log(f"!! [colab] sign-out failed: {detail}")
        self._after_change()


def _cli_main(argv: list[str] | None = None) -> int:
    import argparse

    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description="Colab OAuth helper")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    lg = sub.add_parser("login")
    lg.add_argument("--port", type=int, default=0)
    lg.add_argument("--timeout", type=int, default=LOGIN_TIMEOUT_S)
    sub.add_parser("logout")
    a = ap.parse_args(argv)
    if a.cmd == "status":
        print(json.dumps(auth_status()))
        return 0
    if a.cmd == "login":
        return run_oauth_login(a.port, a.timeout)
    ok, detail = auth_logout()
    print(f"LOGOUT {detail}" if ok else f"LOGOUT_ERROR {detail}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_cli_main())
