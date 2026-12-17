"""Colab API client: CCU balance, sessions, restore/assign, keepalive/heartbeat, and file fetch."""

from __future__ import annotations

import base64
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

from collabosm.colab.compat import (
    ensure_termios_compat,
    extra_session_fields,
    legacy_keep_alive,
)
from collabosm.config import VM_DIR

NO_WINDOW = {"creationflags": 0x08000000} if os.name == "nt" else {}
SESSION_LINE = re.compile(
    r"^\s*\[(?P<name>[^\]]*)\]\s+(?P<endpoint>\S+)\s*\|\s*Hardware:\s*(?P<hw>[^|\n]+)",
    re.M,
)
HEARTBEAT_MARK = "HEARTBEAT_LINE "
HEARTBEAT_EXEC_S = 40
HEARTBEAT_LIMIT_S = 55
COLAB_REGISTRY = Path.home() / ".config" / "colab-cli" / "sessions.json"
CLI_NEW_SESSION = re.compile(r"^\[colab\] Creating session '([A-Za-z0-9_-]+)'\.\.\.$")
CLI_ALLOC_RETRY = re.compile(r"Assignment request failed; retrying in (\d+)s")


def _clean_output(text: str) -> str:
    return text.replace("\x00", "").replace("\r", "")


def _suppress_stop(runtime: Any) -> None:
    with contextlib.suppress(Exception):
        runtime.stop()


def needs_sign_in(out: str) -> bool:
    return "To authorize colab-cli" in out or "Enter the authorization code" in out


def parse_sessions(out: str) -> list[dict[str, Any]]:
    found = [
        {"name": m.group("name"), "endpoint": m.group("endpoint"), "hardware": m.group("hw").strip()}
        for m in SESSION_LINE.finditer(out)
    ]
    if not found:
        found = [
            {"name": None, "endpoint": None, "hardware": m.group(1)}
            for m in re.finditer(r"^\s*(A100|T4|L4|H100|G4)\b", out, re.M)
        ]
    return found


def _session_rows(assignments: list[Any], records: dict[str, Any]) -> list[dict[str, Any]]:
    """Only non-secret identifiers from the CLI SDK. Missing identity is inconclusive."""
    names: dict[str, list[str]] = {}
    for name, record in records.items():
        names.setdefault(record.endpoint, []).append(name)
    rows = []
    for item in assignments:
        if not isinstance(item.endpoint, str) or not item.endpoint:
            raise ValueError("Missing Colab endpoint")
        linked = names.get(item.endpoint, [])
        gpu = getattr(item, "accelerator", None)
        rows.append({
            "name": linked[0] if len(linked) == 1 else None,
            "endpoint": item.endpoint,
            "hardware": str(getattr(gpu, "value", gpu) or "unknown"),
        })
    return rows


def _sdk_sessions() -> list[dict[str, Any]]:
    ensure_termios_compat()
    from colab_cli.common import state

    return _session_rows(state.client.list_assignments(), state.store.list())


def _subproc_env() -> dict[str, str]:
    return dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")


def colab_cli_argv() -> list[str]:
    exe = os.environ.get("COLAB")
    installed = exe or shutil.which("colab")
    return [installed] if installed else [sys.executable, "-m", "collabosm.colab.cli_bridge"]


@dataclass(slots=True)
class KeepaliveResult:
    kind: str  # "ok" | "gone" | "error"
    endpoint: str | None = None
    reattached: bool = False
    error: str | None = None
    heartbeat: dict[str, Any] | None = None
    heartbeat_error: str | None = None


class ColabClient:
    """Operations against Google Colab via google-colab-cli."""

    def supported_gpus(self) -> list[str] | None:
        """Discover accelerator names from the CLI that actually performs allocation."""
        code, output = self.run_cli(["new", "--help"], timeout=10)
        help_text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", output).replace("│", " ")
        match = re.search(r"GPU accelerator variant\.\s*Supported:\s*([\w,\s-]+)\.", help_text)
        if code or not match:
            return None
        return list(dict.fromkeys(gpu.strip().upper() for gpu in match[1].split(",")))

    def run_cli(self, args: list[str], *, timeout: float | None = 120.0) -> tuple[int, str]:
        if args[:1] == ["upload"] and os.name != "nt" and os.environ.get("COLLABOSM_EXEC_TRANSPORT") != "kernel":
            session, source, destination = args[2:5]
            encoded = base64.b64encode(Path(source).read_bytes()).decode("ascii")
            code = ("import base64,pathlib\n"
                    f"pathlib.Path({destination!r}).write_bytes(base64.b64decode({encoded!r}))\n"
                    "print('UPLOADED')")
            ok, output = self.exec_code(session, code, timeout=timeout or 120)
            return (0 if ok else 1), output
        argv = colab_cli_argv() + list(args)
        try:
            res = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                stdin=subprocess.DEVNULL,
                env=_subproc_env(),
                **NO_WINDOW,
            )
            return res.returncode, _clean_output((res.stdout or "") + (res.stderr or ""))
        except subprocess.TimeoutExpired as exc:
            part = exc.stdout or ""
            if isinstance(part, bytes):
                part = part.decode("utf-8", "replace")
            return 124, _clean_output(part) + f"\n[timed out after {timeout}s]"
        except OSError as exc:
            return 127, f"!! cannot run {argv[0]}: {exc!r}"

    def _run_allocation_cli(self, args: list[str], emit: Callable[[str], None]) -> tuple[int, str | None]:
        """Keep the CLI's own retry policy and stream only allocation diagnostics."""
        name = None
        try:
            with subprocess.Popen(
                colab_cli_argv() + args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                env=_subproc_env(), **NO_WINDOW,
            ) as process:
                assert process.stdout is not None
                for raw in process.stdout:
                    line = _clean_output(raw).strip()
                    if announcement := CLI_NEW_SESSION.fullmatch(line):
                        name = announcement.group(1)
                        emit(f"[allocation] CLI session {name}; waiting for assignment")
                    elif retry := CLI_ALLOC_RETRY.search(line):
                        emit(f"[allocation] Colab CLI will retry in {retry.group(1)} s")
                    elif line.startswith((
                        "[colab] Allocation refused", "[colab] Allocation request for",
                        "[colab] Backend rejected accelerator", "[colab] Backend returned HTTP",
                    )):
                        emit(line)
                return process.wait(), name
        except OSError:
            emit("[allocation] Could not start the configured Colab CLI")
            return 127, None

    def fetch_balance(self) -> dict[str, Any]:
        """Query Colab /tun/m/ccu-info for live compute-unit balance and burn rate."""
        ensure_termios_compat()
        from colab_cli.common import state

        client = state.client
        r = client.session.request(
            "GET",
            urljoin(client.colab_domain, "/tun/m/ccu-info"),
            params={"authuser": "0"},
            headers={"Accept": "application/json"},
            timeout=30,
        )
        body = r.text
        if body.startswith(")]}'"):
            body = body.split("\n", 1)[1] if "\n" in body else body[4:]
        if not r.ok:
            raise RuntimeError(f"HTTP {r.status_code}")
        data = json.loads(body)
        return {
            "cu": data.get("currentBalance"),
            "rate": data.get("consumptionRateHourly"),
            "assignments": data.get("assignmentsCount"),
            "checked_at": time.time(),
        }

    def list_sessions(self, *, timeout: float = 120.0) -> tuple[list[dict[str, Any]] | None, str, bool]:
        """Return (sessions_or_None, raw_tail, sign_in_required)."""
        # The in-process SDK avoids a fresh Python/CLI import per status or job
        # poll. Never mistake an exception or partial CLI output for absence.
        if not os.environ.get("COLAB"):
            started = time.monotonic()
            found: list[list[dict[str, Any]]] = []

            def probe() -> None:
                try:
                    found.append(_sdk_sessions())
                except Exception:
                    return  # The CLI below can also report interactive sign-in.

            worker = threading.Thread(target=probe, daemon=True)
            worker.start()
            worker.join(timeout)
            if worker.is_alive():
                return None, "Colab assignment query timed out", False
            if found:
                return found[0], f"Colab SDK listed {len(found[0])} assignments", False
            timeout = max(0.1, timeout - (time.monotonic() - started))
        _rc, out = self.run_cli(["sessions"], timeout=timeout)
        sign_in = needs_sign_in(out)
        sessions = parse_sessions(out)
        raw = "\n".join(out.splitlines()[-6:])
        answered = bool(sessions) or "No active sessions found" in out or "No active sessions." in out
        complete = not _rc and answered and not sign_in and all(row["endpoint"] for row in sessions)
        return (sessions if complete else None), raw, sign_in

    def fetch_file(self, session: str, remote_path: str, *, timeout: float = 90.0) -> str | None:
        """Download a small file from the VM via the contents API (`colab download`)."""
        if os.name != "nt" and os.environ.get("COLLABOSM_EXEC_TRANSPORT") != "kernel":
            code = ("import pathlib,base64\n"
                    f"p=pathlib.Path({remote_path!r})\n"
                    "print('FILE_DATA '+base64.b64encode(p.read_bytes()).decode() if p.is_file() else 'FILE_MISSING')")
            ok, output = self.exec_code(session, code, timeout=min(timeout, 30))
            if ok:
                for line in output.splitlines():
                    if line.startswith("FILE_DATA "):
                        return base64.b64decode(line[10:]).decode("utf-8", "replace").strip()
            return None
        with tempfile.TemporaryDirectory(prefix="collabosm-fetch-") as work:
            dest = Path(work) / "file"
            self.run_cli(["download", "-s", session, remote_path, str(dest)], timeout=timeout)
            if dest.exists() and dest.stat().st_size > 0:
                return dest.read_text(encoding="utf-8", errors="replace").strip()
        return None

    def stop_session(
        self,
        session: str,
        endpoint: str | None = None,
        *,
        on_line: Callable[[str], None] | None = None,
    ) -> int:
        emit = on_line or (lambda _s: None)
        if not session:
            emit("[down] no CLI session identity; refusing shutdown")
            return 2
        if endpoint:
            ensure_termios_compat()
            from colab_cli.common import state

            record = state.store.get(session)
            if record is not None and record.endpoint != endpoint:
                emit("[down] session now names a different endpoint; refusing shutdown")
                return 2
        if endpoint:
            res = self.keepalive(session, endpoint, ping=False, heartbeat=False)
            if res.kind == "ok":
                suffix = " reattached" if res.reattached else ""
                emit(f"[down] KEEPALIVE ok {res.endpoint}{suffix}")
            elif res.kind == "gone":
                emit("[down] KEEPALIVE_GONE")
            else:
                emit(f"[down] KEEPALIVE_ERROR {res.error}")
        emit(f"[down] stopping '{session}' ...")
        rc, out = self.run_cli(["stop", "-s", session], timeout=300)
        for line in out.splitlines():
            emit(line)
        if rc != 0:
            emit("[down] stop returned nonzero")
        emit("[down] remaining server-side assignments:")
        _src, sout = self.run_cli(["sessions"], timeout=120)
        for line in sout.splitlines():
            emit("  " + line)
        return rc

    def keepalive(
        self,
        session: str,
        endpoint_hint: str | None = None,
        *,
        ping: bool = True,
        heartbeat: bool = False,
    ) -> KeepaliveResult:
        """Heal dropped CLI session records and optionally execute vm/heartbeat.py on the kernel."""
        ensure_termios_compat()
        try:
            from colab_cli.common import state
            from colab_cli.state import SessionState

            def listing() -> dict[str, Any]:
                return {a.endpoint: a for a in state.client.list_assignments()}

            live = listing()
            rec = state.store.get(session)
            candidates = [e for e in ((rec.endpoint if rec is not None else None), endpoint_hint) if e]
            if not candidates:
                return KeepaliveResult(kind="error", error=f"no local record for {session} and no endpoint")

            for _ in range(2):
                if any(e in live for e in candidates):
                    break
                time.sleep(3)
                live = listing()

            endpoint = next((e for e in candidates if e in live), None)
            if endpoint is None:
                return KeepaliveResult(kind="gone")

            if ping:
                legacy_keep_alive(state.client, endpoint)

            assignment = live[endpoint]
            reattached = False
            if rec is None or rec.endpoint != endpoint:
                claimed = {s.endpoint for n, s in state.store.list().items() if n != session}
                if endpoint in claimed:
                    return KeepaliveResult(
                        kind="error", error=f"{endpoint} is registered under another session name"
                    )
                state.store.add(
                    SessionState(
                        name=session,
                        token=assignment.runtime_proxy_info.token,
                        url=assignment.runtime_proxy_info.url,
                        endpoint=endpoint,
                        variant="GPU",
                        accelerator=getattr(assignment.accelerator, "value", str(assignment.accelerator)),
                        **extra_session_fields(SessionState, assignment),
                    )
                )
                with contextlib.suppress(Exception):
                    state.history.log_event(
                        session, "session_registered", {"endpoint": endpoint, "by": "collabosm"}
                    )
                reattached = True
            else:
                fresh = dict(
                    extra_session_fields(type(rec), assignment),
                    token=assignment.runtime_proxy_info.token,
                    url=assignment.runtime_proxy_info.url,
                )
                if any(getattr(rec, k, None) != v for k, v in fresh.items()):
                    for k, v in fresh.items():
                        setattr(rec, k, v)
                    state.store.add(rec)

            if not (heartbeat and ping):
                return KeepaliveResult(kind="ok", endpoint=endpoint, reattached=reattached)

            ok, detail = self._heartbeat_within(state, session)
            with contextlib.suppress(Exception):
                state.history.log_event(
                    session,
                    "heartbeat",
                    {"ok": ok, "by": "collabosm", ("line" if ok else "error"): detail},
                )
            if ok:
                return KeepaliveResult(
                    kind="ok", endpoint=endpoint, reattached=reattached, heartbeat=json.loads(detail)
                )
            return KeepaliveResult(
                kind="ok", endpoint=endpoint, reattached=reattached, heartbeat_error=detail
            )
        except Exception as exc:
            return KeepaliveResult(kind="error", error=repr(exc)[:200])

    def _refresh_session_proxy(self, state: Any, session: str) -> Any:
        rec = state.store.get(session)
        if rec is None:
            return None
        with contextlib.suppress(Exception):
            for a in state.client.list_assignments():
                if a.endpoint == rec.endpoint:
                    rec.token = a.runtime_proxy_info.token
                    rec.url = a.runtime_proxy_info.url
                    state.store.add(rec)
                    break
        return rec

    def _exec_on_runtime(
        self, state: Any, session: str, code: str, *, timeout: float = 45.0
    ) -> tuple[bool, str, str | None, int]:
        from colab_cli.runtime import ColabRuntime

        rec = state.store.get(session)
        if rec is None:
            return False, "", "no local record", 0

        def keep(attr: str) -> Callable[[Any], None]:
            def on(value: Any) -> None:
                setattr(rec, attr, value)
                state.store.add(rec)

            return on

        runtime = ColabRuntime(
            rec.url,
            rec.token,
            kernel_id=rec.kernel_id,
            session_id=rec.session_id,
            on_kernel_started=keep("kernel_id"),
            on_session_started=keep("session_id"),
        )
        t0 = time.time()
        outputs: list[Any] = []
        try:
            outputs = runtime.execute_code(code, timeout=timeout) or []
        finally:
            # Closing Jupyter WS channels can stall on dropped proxies; never block caller.
            threading.Thread(target=lambda: _suppress_stop(runtime), daemon=True).start()
        ms = int((time.time() - t0) * 1000)
        text_parts: list[str] = []
        err: str | None = None
        for o in outputs:
            if not isinstance(o, dict):
                continue
            if o.get("output_type") == "error":
                err = f"{o.get('ename')}: {o.get('evalue')}"
            elif o.get("output_type") == "stream" or "text" in o:
                t = o.get("text")
                text_parts.append("".join(t) if isinstance(t, list) else str(t or ""))
        return err is None, "".join(text_parts), err, ms

    def exec_code(
        self,
        session: str,
        code: str,
        *,
        timeout: float = 45.0,
        refresh: bool = True,
    ) -> tuple[bool, str]:
        """Run Python on the remote Colab kernel with a hard thread timeout."""
        ensure_termios_compat()
        from colab_cli.common import state

        if os.name != "nt" and os.environ.get("COLLABOSM_EXEC_TRANSPORT") != "kernel":
            from collabosm.config import default_state_dir
            from collabosm.transport import SSHTransport

            record = state.store.get(session)
            if record is None:
                return False, "No registered CLI session; SSH will not allocate one"
            try:
                transport = getattr(self, "_ssh_transport", None) or SSHTransport(default_state_dir())
                self._ssh_transport = transport
                transport.ensure(session, record.endpoint)
                return transport.exec_python(code, timeout=timeout)
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                return False, f"SSH execution unavailable: {type(exc).__name__}: {str(exc)[-200:]}"

        attempts = 2 if refresh else 1
        last_res: tuple[bool, str] = (False, "no result")
        for attempt in range(attempts):
            if refresh:
                self._refresh_session_proxy(state, session)

            box: dict[str, tuple[bool, str]] = {}

            def worker(out_box: dict[str, tuple[bool, str]] = box) -> None:
                try:
                    ok, text, err, _ms = self._exec_on_runtime(state, session, code, timeout=timeout)
                    out_box["r"] = (ok, text if ok else f"{text}\n{err}".strip())
                except Exception as exc:
                    out_box["r"] = (False, repr(exc)[:300])

            th = threading.Thread(target=worker, daemon=True)
            th.start()
            grace = min(10.0, max(0.05, timeout))
            th.join(timeout + grace)
            last_res = box.get("r") or (False, f"kernel execution timed out after {int(timeout + grace)} s")
            if last_res[0] or attempt + 1 >= attempts:
                return last_res
            if "Connection was lost" not in last_res[1] and "WebSocket" not in last_res[1]:
                return last_res
            time.sleep(1.0)
        return last_res

    def _run_kernel_heartbeat(self, state: Any, session: str) -> tuple[bool, str]:
        code = (VM_DIR / "heartbeat.py").read_text(encoding="utf-8")
        _ok, text, err, ms = self._exec_on_runtime(state, session, code, timeout=HEARTBEAT_EXEC_S)
        for line in text.splitlines():
            if line.startswith(HEARTBEAT_MARK):
                payload = line[len(HEARTBEAT_MARK) :].strip()
                try:
                    json.loads(payload)
                except ValueError:
                    break
                return True, payload
        return False, (err or f"the kernel printed no heartbeat ({ms} ms)")[:200]

    def _heartbeat_within(
        self, state: Any, session: str, limit: float = HEARTBEAT_LIMIT_S
    ) -> tuple[bool, str]:
        box: dict[str, tuple[bool, str]] = {}

        def worker() -> None:
            try:
                box["r"] = self._run_kernel_heartbeat(state, session)
            except Exception as exc:
                box["r"] = (False, repr(exc)[:200])

        th = threading.Thread(target=worker, daemon=True)
        th.start()
        th.join(limit)
        return box.get("r") or (False, f"no answer from the kernel within {int(limit)} s")

    def restore_or_create(
        self,
        session: str | None = None,
        *,
        accelerator: str,
        shape: str = "hm",
        min_vram_gib: float = 0.0,
        max_vram_gib: float | None = None,
        force_new: bool = False,
        verify: bool = True,
        on_line: Callable[[str], None] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Create through the CLI without a name, or attach one explicitly selected ID."""
        ensure_termios_compat()
        from colab_cli.common import state

        emit = on_line or (lambda _s: None)
        records = state.store.list()
        # The old default was a label, never an identity to create or adopt.
        requested = session if session and session != "collabosm" else None
        created = False
        rc = 0
        if requested and not force_new:
            record = records.get(requested)
            if record is None:
                emit("[allocation] selected CLI session does not exist; no new VM was requested")
                return 5, {}
        else:
            args = ["new", "--gpu", accelerator]
            if shape == "hm":
                args.append("--high-mem")
            rc, name = self._run_allocation_cli(args, emit)
            record = state.store.get(name) if name and name not in records else None
            if record is None:
                # An ambiguous allocation must not be retried or guessed.
                emit("[allocation] allocation result is unknown; reconcile Colab before starting again")
                return rc or 12, {"allocation_unknown": True}
            created = True
        result: dict[str, Any] = {
            "session": record.name,
            "name": record.name,
            "endpoint": record.endpoint,
            "created": created,
            "granted_shape": getattr(record, "machine_shape", None),
        }
        emit("COLLABOSM_EVENT " + json.dumps({"type": "allocation", **result}))
        if rc:
            emit("[allocation] CLI returned an error after registering an allocation; VM preserved")
            return rc, result
        actual = getattr(record, "accelerator", accelerator)
        if actual != accelerator:
            emit("[allocation] accelerator differs from requested profile; VM preserved")
            return 6, result
        if verify:
            info = self._probe_gpu(record.name, emit=emit)
            result["probe"] = info
            if info is None:
                emit("[allocation] probe unavailable; VM preserved for retry")
                return 11, result
            vram = info.get("vram_GiB")
            if vram is None or vram < min_vram_gib or (max_vram_gib is not None and vram > max_vram_gib):
                emit("[allocation] measured VRAM does not match this profile; VM preserved")
                return 6, result
            emit(f"[restore] box: {info.get('device')} | vram {vram:.1f} GiB | ram {info.get('ram_GiB')} GiB")
        emit(f"[restore] ready: session '{record.name}' -> {record.endpoint}")
        return 0, result

    def _probe_gpu(
        self,
        session: str,
        *,
        attempts: int = 6,
        emit: Callable[[str], None] | None = None,
    ) -> dict[str, Any] | None:
        probe_code = (VM_DIR / "probe_gpu.py").read_text(encoding="utf-8")
        for i in range(1, attempts + 1):
            _ok, out = self.exec_code(session, probe_code, timeout=45.0, refresh=True)
            for line in out.splitlines():
                if line.startswith("PROBE "):
                    try:
                        return json.loads(line[len("PROBE ") :])
                    except ValueError:
                        pass
            if i < attempts:
                if emit:
                    emit(f"[restore] probe {i}/{attempts} did not answer yet; waiting 15 s")
                time.sleep(15)
        return None
