"""Colab API client: CCU balance, sessions, restore/assign, keepalive/heartbeat, and file fetch."""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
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
    r"^\s*\[(?P<name>[^\]]+)\]\s+(?P<endpoint>\S+)\s*\|\s*Hardware:\s*(?P<hw>[^|\n]+)",
    re.M,
)
HEARTBEAT_MARK = "HEARTBEAT_LINE "
HEARTBEAT_EXEC_S = 40
HEARTBEAT_LIMIT_S = 55
COLAB_REGISTRY = Path.home() / ".config" / "colab-cli" / "sessions.json"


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


def _subproc_env() -> dict[str, str]:
    return dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")


def colab_cli_argv() -> list[str]:
    exe = os.environ.get("COLAB")
    return [exe] if exe else [sys.executable, "-m", "collabosm.colab.cli_bridge"]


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

    def run_cli(self, args: list[str], *, timeout: float | None = 120.0) -> tuple[int, str]:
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
        _rc, out = self.run_cli(["sessions"], timeout=timeout)
        sign_in = needs_sign_in(out)
        sessions = parse_sessions(out)
        raw = "\n".join(out.splitlines()[-6:])
        answered = bool(sessions) or "No active sessions found" in out
        return (sessions if answered else None), raw, sign_in

    def fetch_file(self, session: str, remote_path: str, *, timeout: float = 90.0) -> str | None:
        """Download a small file from the VM via the contents API (`colab download`)."""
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
        session: str,
        *,
        accelerator: str,
        shape: str = "hm",
        min_vram_gib: float = 70.0,
        max_vram_gib: float | None = None,
        force_new: bool = False,
        verify: bool = True,
        on_line: Callable[[str], None] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Re-attach an existing/orphaned Colab assignment or create one with explicit shape=hm."""
        ensure_termios_compat()
        emit = on_line or (lambda _s: None)
        from colab_cli.client import ColabRequestError, Shape, TooManyAssignmentsError
        from colab_cli.commands.session import Accelerator, Variant
        from colab_cli.common import state
        from colab_cli.state import SessionState

        def _attached_shape(assignment: Any) -> str:
            return str(getattr(getattr(assignment, "machine_shape", None), "name", "?"))

        def _describe(assignment: Any) -> str:
            acc = getattr(getattr(assignment, "accelerator", None), "value", "?")
            return f"{assignment.endpoint} accel={acc} shape={_attached_shape(assignment)}"

        def _claimed(except_name: str) -> dict[str, str]:
            try:
                reg = json.loads(COLAB_REGISTRY.read_text(encoding="utf-8"))
            except Exception:
                return {}
            return {
                rec["endpoint"]: name
                for name, rec in reg.items()
                if name != except_name and isinstance(rec, dict) and rec.get("endpoint")
            }

        def _register(
            endpoint: str, token: str, url: str, accel: str, shape_note: str, assignment: Any = None
        ) -> None:
            state.store.add(
                SessionState(
                    name=session,
                    token=token,
                    url=url,
                    endpoint=endpoint,
                    variant="GPU",
                    accelerator=accel,
                    **(extra_session_fields(SessionState, assignment) if assignment else {}),
                )
            )
            with contextlib.suppress(Exception):
                state.history.log_event(
                    session,
                    "session_registered",
                    {"endpoint": endpoint, "accelerator": accel, "shape": shape_note},
                )

        try:
            live = list(state.client.list_assignments())
        except Exception as exc:
            emit(f"[restore] cannot read assignments: {exc!r}")
            return 5, {}

        mine = state.store.get(session)
        caught = _claimed(session)
        for _ in range(2):
            if not mine or any(a.endpoint == mine.endpoint for a in live):
                break
            emit(f"[restore] {mine.endpoint} is not listed; asking again in 5 s before treating it as gone")
            time.sleep(5)
            try:
                live = list(state.client.list_assignments())
            except Exception as exc:
                emit(f"[restore] cannot read assignments: {exc!r}")
                return 5, {}

        if mine and any(a.endpoint == mine.endpoint for a in live):
            a = next(a for a in live if a.endpoint == mine.endpoint)
            legacy_keep_alive(state.client, mine.endpoint)
            _register(
                a.endpoint,
                a.runtime_proxy_info.token,
                a.runtime_proxy_info.url,
                accelerator,
                _attached_shape(a),
                assignment=a,
            )
            emit(f"[restore] re-issued token for existing registration: {_describe(a)}")
            endpoint, granted, created = a.endpoint, _attached_shape(a), False
        else:
            adopt = [
                a
                for a in live
                if (not session or a.endpoint not in caught)
                and getattr(getattr(a, "accelerator", None), "value", "") == accelerator
            ]
            if adopt and not force_new:
                a = adopt[0]
                if not session and a.endpoint in caught:
                    session = caught[a.endpoint]
                legacy_keep_alive(state.client, a.endpoint)
                _register(
                    a.endpoint,
                    a.runtime_proxy_info.token,
                    a.runtime_proxy_info.url,
                    accelerator,
                    _attached_shape(a),
                    assignment=a,
                )
                emit(f"[restore] adopted orphaned assignment {_describe(a)} (no new VM, no new billing)")
                endpoint, granted, created = a.endpoint, _attached_shape(a), False
            else:
                for a in live:
                    mark = " (claimed by another local session)" if a.endpoint in caught else ""
                    emit(f"[restore] live: {_describe(a)}{mark}")
                acc_enum = getattr(Accelerator, accelerator.upper(), None)
                if acc_enum is None:
                    emit(f"[restore] unknown accelerator {accelerator}")
                    return 2, {}

                shape_enum = Shape.HIGH_RAM if shape == "hm" else Shape.STANDARD
                res = None
                for attempt in range(1, 4):
                    try:
                        res = state.client.assign(
                            uuid.uuid4(),
                            variant=Variant.GPU,
                            accelerator=acc_enum,
                            shape=shape_enum,
                        )
                        break
                    except TooManyAssignmentsError:
                        emit("[restore] too many assignments on this account")
                        return 3, {}
                    except ColabRequestError as exc:
                        body = (getattr(exc, "response_body", "") or "").strip()[:300]
                        is_transient = getattr(exc, "status_code", None) in (502, 503, 504) or "503" in str(exc) or "503" in body
                        if is_transient and attempt < 3:
                            wait_s = 3 * attempt
                            emit(f"[restore] transient Colab 503 on assign ({attempt}/3); retrying in {wait_s} s")
                            time.sleep(wait_s)
                            continue
                        emit(f"[restore] assign failed: {type(exc).__name__}: {exc} {body}".rstrip())
                        return 4, {}
                    except Exception as exc:
                        emit(f"[restore] assign failed: {type(exc).__name__}: {exc}")
                        return 4, {}
                if res is None:
                    return 4, {}

                _register(
                    res.endpoint,
                    res.runtime_proxy_info.token,
                    res.runtime_proxy_info.url,
                    acc_enum.value,
                    shape,
                    assignment=res,
                )
                granted = "?"
                try:
                    for a in state.client.list_assignments():
                        if a.endpoint == res.endpoint:
                            granted = _attached_shape(a)
                except Exception:
                    pass
                emit(f"[restore] created {session} endpoint={res.endpoint} granted shape={granted}")
                endpoint, created = res.endpoint, True

        result: dict[str, Any] = {
            "name": session,
            "endpoint": endpoint,
            "granted_shape": granted,
            "created": created,
        }

        if verify:
            info = self._probe_gpu(session, emit=emit)
            if info is None:
                emit("[restore] !! the VM did not answer the probe; the kernel may still be starting")
                result["probe"] = None
                if max_vram_gib is not None:
                    emit("[restore] !! refusing a size-capped recipe without a VRAM measurement")
                    if created:
                        self.run_cli(["stop", "-s", session], timeout=300)
                        result["stopped"] = True
                    return 11, result
            else:
                result["probe"] = info
                vram = info.get("vram_GiB")
                emit(
                    f"[restore] box: {info.get('device')} | vram {vram if vram is not None else -1:.1f} GiB | "
                    f"ram {info.get('ram_GiB')} GiB | cc {info.get('cc')} | "
                    f"python {info.get('python')} | disk {info.get('disk_free')} free"
                )
                if vram is not None and vram < min_vram_gib:
                    emit(
                        f"[restore] !! {vram:.1f} GiB VRAM is below the {min_vram_gib:.1f} GiB this recipe needs."
                    )
                    if created or shape == "hm":
                        emit(f"[restore]    stopping {session} now, before any download; exit 6")
                        self.run_cli(["stop", "-s", session], timeout=300)
                        result["stopped"] = True
                    return 6, result
                if max_vram_gib is not None and (vram is None or vram > max_vram_gib):
                    emit(
                        f"[restore] !! refusing size-capped recipe: measured VRAM "
                        f"{'unknown' if vram is None else f'{vram:.1f} GiB'} exceeds cap {max_vram_gib:.1f} GiB"
                    )
                    if created:
                        emit(f"[restore]    stopping the newly-created {session} before upload; exit 11")
                        self.run_cli(["stop", "-s", session], timeout=300)
                        result["stopped"] = True
                    return 11, result

        result["session"] = session
        emit(f"[restore] ready: session '{session}' -> {endpoint}")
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
