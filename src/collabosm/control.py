"""Control Plane orchestrator: confirmation gate, provisioning lifecycle, coupling, and safety guards."""

from __future__ import annotations

import collections
import contextlib
import ctypes
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from collabosm import recipes as registry
from collabosm.colab.auth import ColabAuth
from collabosm.colab.client import ColabClient, KeepaliveResult
from collabosm.colab.compat import hf_token_present
from collabosm.config import PACKAGE_DIR, VM_DIR, ServerSettings
from collabosm.credentials import new_key
from collabosm.ledger import LedgerStore
from collabosm.lifecycle import (
    EVENT_MARK,
    ControllerLease,
    OperationJournal,
    load_allocation,
    save_allocation,
)
from collabosm.local_access import local_identity
from collabosm.payloads import sync_payloads
from collabosm.redaction import redact
from collabosm.telemetry import VM_TELEMETRY
from collabosm.transport import SSHTransport

STAGE_SPAN = {
    "requesting": (0.0, 8.0),
    "uploading": (8.0, 14.0),
    "bootstrapping": (14.0, 60.0),
    "loading": (60.0, 98.0),
}
STAGE_SECS = {
    "requesting": 120.0,
    "uploading": 120.0,
    "bootstrapping": 330.0,
    "loading": 300.0,
}
VM_STAGES = {
    "probing": "bootstrapping",
    "runtime": "bootstrapping",
    "weights": "bootstrapping",
    "env": "bootstrapping",
    "bootstrapped": "bootstrapping",
    "loading": "loading",
    "ready": "loading",
    "serve_failed": "loading",
    "serve_timeout": "loading",
    "ready_no_tunnel": "loading",
}
STAGE_ORDER = ["idle", "requesting", "uploading", "bootstrapping", "loading", "ready"]

LINK_EVERY_S = 20
STATUS_EVERY_S = 20
LINK_FAILS_TO_ASK_VM = 3
SESSIONS_EVERY_S = 300
NO_ADOPT_AFTER_STOP_S = 120
BALANCE_EVERY_S = 60
KEEPALIVE_EVERY_S = 180
KEEPALIVE_FIRST_S = 30
HEARTBEAT_EVERY_S = 600
HEARTBEAT_RETRY_S = 60
HEARTBEAT_LOG_MAX = 2 * 2**20
GONE_AFTER_S = 60

NO_ENDPOINT: dict[str, Any] = {"base": None, "key": None, "key_pending": False}
NO_LINK: dict[str, Any] = {
    "ok": None,
    "latency_ms": None,
    "fails": 0,
    "checked_at": None,
    "code": None,
    "ok_at": None,
    "down_since": None,
}
NO_HOLD: dict[str, Any] = {"holding": False, "at": None, "ok": None, "err": None}
NO_BEAT: dict[str, Any] = {"at": None, "ok": None, "err": None, "data": None, "tried_at": None}
ENDPOINT_ID = re.compile(r"^[A-Za-z0-9-]+$")
NO_WINDOW = {"creationflags": 0x08000000} if os.name == "nt" else {}


class ColabAuthProtocol(Protocol):
    def snapshot(self) -> dict[str, Any]: ...
    def stage(self) -> str: ...
    def ready(self) -> bool: ...
    def settled(self, timeout: float = 15.0) -> dict[str, Any]: ...
    def probe(self) -> dict[str, Any]: ...
    def install(self) -> dict[str, Any]: ...
    def connect(self) -> dict[str, Any]: ...
    def cancel(self) -> dict[str, Any]: ...
    def check(self) -> dict[str, Any]: ...
    def disconnect(self) -> dict[str, Any]: ...


class ColabBackendProtocol(Protocol):
    def supported_gpus(self) -> list[str] | None: ...
    def fetch_balance(self) -> dict[str, Any]: ...
    def list_sessions(self, *, timeout: float = 120.0) -> tuple[list[dict[str, Any]] | None, str, bool]: ...
    def fetch_file(self, session: str, remote_path: str, *, timeout: float = 90.0) -> str | None: ...
    def stop_session(
        self, session: str, endpoint: str | None = None, *, on_line: Callable[[str], None] | None = None
    ) -> int: ...
    def keepalive(
        self,
        session: str,
        endpoint_hint: str | None = None,
        *,
        ping: bool = True,
        heartbeat: bool = False,
    ) -> KeepaliveResult: ...


class ProvisionJobHandle(Protocol):
    def lines(self) -> Any: ...
    def wait(self) -> int: ...
    def terminate(self) -> None: ...


class ProvisionLauncherProtocol(Protocol):
    def launch_up(
        self, *, session: str, recipe: dict[str, Any], recipes_file: Path
    ) -> tuple[ProvisionJobHandle, str]: ...


class _SubprocessJobHandle:
    def __init__(self, proc: subprocess.Popen[str]) -> None:
        self._proc = proc

    def lines(self) -> Any:
        assert self._proc.stdout is not None
        return self._proc.stdout

    def wait(self) -> int:
        return self._proc.wait()

    def terminate(self) -> None:
        if self._proc.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                if os.name == "nt":
                    self._proc.terminate()
                else:
                    os.killpg(self._proc.pid, signal.SIGTERM)


class SubprocessProvisionLauncher:
    """Spawns `python -m collabosm.colab.provisioner up` inside the active uv environment."""

    def __init__(self, state_dir: Path) -> None:
        self.state_dir = state_dir


    def launch_up(
        self, *, session: str, recipe: dict[str, Any], recipes_file: Path
    ) -> tuple[ProvisionJobHandle, str]:
        argv = [
            sys.executable,
            "-u",
            "-m",
            "collabosm.colab.provisioner",
            "up",
            "--session",
            session,
            "--recipe",
            recipe["id"],
            "--recipes-file",
            str(recipes_file),
        ]
        for k, v in (recipe.get("overrides") or {}).items():
            argv += ["--override", f"{k}={v}"]
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", COLLABOSM_STATE_DIR=str(self.state_dir))
        proc = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            start_new_session=os.name != "nt",
            **NO_WINDOW,
        )
        return _SubprocessJobHandle(proc), " ".join(argv)


def _note(key: str, **args: Any) -> dict[str, Any]:
    return {"k": key, "a": args}


def _sanitize(text: str) -> str:
    return redact(text)


def root_of(base: str) -> str:
    trimmed = base.rstrip("/")
    return trimmed[:-3] if trimmed.endswith("/v1") else trimmed


def _is_loopback(url: str) -> bool:
    return (urllib.parse.urlsplit(url).hostname or "") in ("127.0.0.1", "localhost", "::1")


def _http_json(url: str, key: str | None = None, timeout: float = 10.0) -> tuple[int, Any, float | None]:
    req = urllib.request.Request(url)
    if key:
        req.add_header("Authorization", "Bearer " + key)
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
            ms = (time.time() - t0) * 1000.0
            try:
                return r.status, json.loads(body), ms
            except ValueError:
                return r.status, None, ms
    except urllib.error.HTTPError as e:
        return e.code, None, (time.time() - t0) * 1000.0
    except Exception:
        return 0, None, None


def _num(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _local_machine(path: Path) -> dict[str, Any]:
    d: dict[str, Any] = {
        "at": int(time.time()),
        "local": True,
        "gpu": None,
        "ram": None,
        "disk": None,
        "uptime_s": None,
    }
    try:
        row = (
            subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                **NO_WINDOW,
            )
            .stdout.strip()
            .splitlines()[0]
        )
        name, used, total, util, temp, power = [x.strip() for x in row.split(",")]
        d["gpu"] = {
            "name": name,
            "used_mib": _num(used),
            "total_mib": _num(total),
            "util_pct": _num(util),
            "temp_c": _num(temp),
            "power_w": _num(power),
        }
    except Exception:
        pass
    try:
        if os.name == "nt":

            class _MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            ms = _MemoryStatus()
            ms.dwLength = ctypes.sizeof(ms)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            total_b, avail_b = ms.ullTotalPhys, ms.ullAvailPhys
        else:
            info: dict[str, int] = {}
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    k, _, v = line.partition(":")
                    info[k] = int(v.split()[0]) * 1024
            total_b, avail_b = info["MemTotal"], info["MemAvailable"]
        d["ram"] = {
            "used_gib": round((total_b - avail_b) / 2**30, 1),
            "total_gib": round(total_b / 2**30, 1),
        }
    except Exception:
        pass
    try:
        du = shutil.disk_usage(path)
        d["disk"] = {"free_gib": round(du.free / 2**30, 1), "total_gib": round(du.total / 2**30, 1)}
    except Exception:
        pass
    return d


def tunnel_view(st: dict[str, Any]) -> dict[str, Any]:
    link, hb = st.get("link") or {}, st.get("heartbeat") or {}
    base = (st.get("endpoint") or {}).get("base")
    if st.get("stage") not in ("ready", "attached") or not base:
        return {"state": "none"}
    view: dict[str, Any] = {
        "url": root_of(base),
        "latency_ms": link.get("latency_ms"),
        "checked_at": link.get("checked_at"),
        "ok_at": link.get("ok_at"),
        "fails": link.get("fails") or 0,
        "code": link.get("code"),
        "down_since": link.get("down_since"),
        "cause": None,
        "beat_at": hb.get("at"),
        "beat_err": hb.get("err") if hb.get("ok") is False else None,
        "beat": None,
    }
    d = hb.get("data") or {}
    if d:
        sv, tn = d.get("server") or {}, d.get("tunnel") or {}
        view["beat"] = {
            "server_proc": sv.get("proc"),
            "server_health": sv.get("health"),
            "tunnel_proc": tn.get("proc"),
            "public": tn.get("public"),
            "public_ms": tn.get("ms"),
        }
    if link.get("ok") is not False:
        view["state"] = "up" if link.get("ok") else "checking"
        return view
    view["state"] = "down"
    if st.get("stage") == "attached":
        return view
    since = link.get("down_since") or 0
    if d and (hb.get("at") or 0) >= since:
        sv, tn = d.get("server") or {}, d.get("tunnel") or {}
        if tn.get("proc") is False:
            view["cause"] = "tunnel_process"
        elif sv.get("proc") is False or sv.get("health") != 200:
            view["cause"] = "server"
        elif tn.get("public") == 200:
            view["cause"] = "local_path"
        else:
            view["cause"] = "tunnel_edge"
    elif hb.get("ok") is False and (hb.get("tried_at") or 0) >= since:
        view["cause"] = "vm_unreachable"
    else:
        view["cause"] = "checking"
    return view


class ControlPlane:
    """Clean, dependency-injected Control Plane with zero mock/fake branches."""

    def __init__(
        self,
        settings: ServerSettings | None = None,
        *,
        colab_auth: ColabAuthProtocol | None = None,
        colab_client: ColabBackendProtocol | None = None,
        launcher: ProvisionLauncherProtocol | None = None,
        http_get: Callable[[str, str | None, float], tuple[int, Any, float | None]] = _http_json,
        hf_checker: Callable[[], bool] = hf_token_present,
        start_background: bool = True,
    ) -> None:
        self.settings = settings or ServerSettings()
        self.state_dir = self.settings.state_dir
        self._lease = ControllerLease(self.state_dir) if start_background and os.name != "nt" else None
        prefs = self.state_dir / "preferences.json"
        if prefs.exists():
            self.settings = ServerSettings.model_validate({**self.settings.model_dump(), **json.loads(prefs.read_text())})
        self.allocation = load_allocation(self.state_dir)
        self.session = (self.allocation or {}).get("session") or self.settings.session
        self.operation_id = uuid.uuid4().hex
        self.operation_created_endpoint: str | None = None
        self.journal = OperationJournal(self.state_dir)
        self._ssh = SSHTransport(self.state_dir)
        self._recover_stale_ssh = self.settings.recover_stale_ssh
        self.renew_path = self.state_dir / "renewal.json"
        self.renewal = json.loads(self.renew_path.read_text()) if self.renew_path.is_file() else None
        self.renew_busy = False
        self.worker_ready = False
        self.active_requests = 0
        self.budget_cu = float(self.settings.budget_cu)
        self.idle_stop_min = int(self.settings.idle_stop_min)
        self.max_session_h = float(self.settings.max_session_h)
        self.external = (
            self.settings.external_endpoint.rstrip("/") if self.settings.external_endpoint else None
        )

        self._reg = registry.load(self.settings.recipes_file)
        self.recipes, self.gpus, self.models = registry.catalog_views(self._reg)
        rates_path = self.state_dir / "observed-rates.json"
        learned = json.loads(rates_path.read_text()) if rates_path.exists() else {}
        for row in self.recipes:
            sample = learned.get(row["gpu"])
            if sample:
                row["rate_observation"] = sample
                row["cu_per_hour"] = sample["cu_per_hour"]
        self._http_get = http_get
        self._hf_present = hf_checker
        self._client: ColabBackendProtocol = colab_client or ColabClient()
        if colab_client is None:
            # The parent must reuse the worker's endpoint-bound master even with --state-dir.
            self._client._ssh_transport = self._ssh
        self._launcher: ProvisionLauncherProtocol = launcher or SubprocessProvisionLauncher(self.state_dir)

        self.lock = threading.RLock()
        self._public_key_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._job: ProvisionJobHandle | None = None
        self.job_recipe: dict[str, Any] | None = None
        self.job_started = 0.0
        self.stage_started = 0.0
        self.last_activity = time.time()
        self.stop_wanted = False
        self.log: collections.deque[str] = collections.deque(maxlen=250)
        self.local_key = local_identity(self.state_dir)

        self.colab: ColabAuthProtocol = colab_auth or ColabAuth(
            log=self._log, on_connected=self._after_connect
        )
        self.ledger = LedgerStore(self.state_dir, budget_cu=self.budget_cu, log=self._log)
        if self.external:
            self.ledger.stale = False

        self.started_here = False
        self.charge_started = 0.0
        self.coupling = False
        self.no_adopt_until = 0.0
        self.server_last_request = 0.0
        self.last_session_count: int | None = None
        self.known_endpoint: str | None = (self.allocation or {}).get("endpoint")
        self.keepalive_busy = False
        self.sessions_failed = False
        self.absent_since: float | None = None
        self.downing = False
        self.epoch = 0

        open_ep = (self.ledger.open_entry or {}).get("endpoint")
        if open_ep and ENDPOINT_ID.match(str(open_ep)):
            self.known_endpoint = str(open_ep)

        self.state: dict[str, Any] = {
            "stage": "failed" if self.allocation else "idle",
            "progress": 0.0,
            "note": _note("idle.pick"),
            "foot": _note("foot.control"),
            "selected": None,
            "live_model": None,
            "metrics": None,
            "recipes": self.recipes,
            "gpus": self.gpus,
            "models": self.models,
            "default_recipe": self._reg.get("default_recipe") or registry.DEFAULT_RECIPE,
            "accelerators": None,
            "budget_cu": self.budget_cu,
            "cu_used": 0.0,
            "cu_left": self.budget_cu,
            "session_hours": 0.0,
            "idle_stop_min": self.idle_stop_min,
            "idle_left_s": None,
            "idle_policy": "frontend",
            "max_session_h": self.max_session_h,
            "endpoint": dict(NO_ENDPOINT),
            "adopted": False,
            "link": dict(NO_LINK),
            "server": None,
            "server_at": None,
            "machine": None,
            "machine_at": None,
            "machine_source": None,
            "vm": None,
            "billing": {"count": None, "sessions": [], "raw": "", "checked_at": None, "ok": None},
            "keepalive": dict(NO_HOLD),
            "heartbeat": dict(NO_BEAT),
            "balance": None,
            "cli": {"colab": "unknown", "where": "uv", "command": None, "checked_at": None},
            "confirm": None,
            "outgoing_model": None,
            "on_start_failure": self.settings.on_start_failure,
            "transport": self.settings.transport,
            "public_tunnel": self.settings.public_tunnel,
            "keep_warm": self.settings.keep_warm,
            "continuous": self.settings.continuous,
        }
        self._refresh_money()

        if self.external:
            with self.lock:
                self.state.update(
                    stage="attached",
                    progress=100.0,
                    live_model=self.settings.external_model or "external",
                    note=_note("attached"),
                    endpoint={
                        "base": self.external,
                        "key": self.settings.external_key,
                        "key_pending": False,
                    },
                    foot=_note("foot.external", base=self.external),
                )
        elif self.ledger.stale:
            op = self.ledger.open_entry or {}
            with self.lock:
                self.state["note"] = _note("ledger.stale", recipe=op.get("recipe"), start=op.get("start"))

        if start_background:
            threading.Thread(target=self._watch, daemon=True).start()
            threading.Thread(target=self._link_loop, daemon=True).start()
            threading.Thread(target=self._probe_cli, daemon=True).start()
            threading.Thread(target=self._telemetry_loop, daemon=True).start()

    def shutdown(self) -> None:
        self._stop_event.set()
        if self._lease:
            self._lease.close()
        # A bounded ControlPersist master can be reused by the next app process.
        # Only allocation release owns transport teardown.

    # ---- money & keys ---------------------------------------------------- #

    def preferences(self, values: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if self._job or self.state["stage"] in ("requesting", "uploading", "bootstrapping", "loading", "stopping"):
                return {"ok": False, "code": "busy"}
            allowed = {
                "on_start_failure", "transport", "public_tunnel", "idle_stop_min", "max_session_h",
                "budget_cu", "budget_start_balance_cu", "keep_warm", "continuous",
            }
            update = {k: v for k, v in values.items() if k in allowed}
            candidate = ServerSettings.model_validate({**self.settings.model_dump(), **update})
            path = self.state_dir / "preferences.json"
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps({k: getattr(candidate, k) for k in allowed}), encoding="utf-8")
            os.replace(temp, path)
            self.settings = candidate
            if not candidate.continuous:
                self._cancel_renewal()
            self.idle_stop_min, self.max_session_h = candidate.idle_stop_min, candidate.max_session_h
            self.budget_cu = candidate.budget_cu
            self.ledger.budget_cu = candidate.budget_cu
            self.state.update({k: getattr(candidate, k) for k in allowed})
            self.state["confirm"] = None
        return {"ok": True, "code": "saved"}

    def public_keys(self, *, label: str | None = None, revoke: str | None = None) -> dict[str, Any]:
        with self._public_key_lock:
            return self._public_keys_locked(label=label, revoke=revoke)

    def _public_keys_locked(self, *, label: str | None = None, revoke: str | None = None) -> dict[str, Any]:
        if (self.state.get("publication") or {}).get("stage") == "starting":
            return {"ok": False, "code": "publication_busy"}
        if not self.session:
            return {"ok": False, "code": "not_live"}
        raw = self._client.fetch_file(self.session, "/content/public-keys.json")
        if not raw:
            return {"ok": False, "code": "publication_disabled"}
        manifest = json.loads(raw)
        secret = None
        if label is not None:
            row, secret = new_key(label)
            manifest["keys"].append(row)
        if revoke:
            for row in manifest["keys"]:
                if row["id"] == revoke:
                    row["revoked_at"] = time.time()
        if label is not None or revoke:
            code = ("import pathlib,os\n"
                    "import json\n"
                    f"assert json.loads(pathlib.Path('/content/public-keys.json').read_text())['generation']=={manifest['generation']!r}, 'Tunnel generation changed; retry'\n"
                    f"p=pathlib.Path('/content/public-keys.tmp');p.write_text({json.dumps(manifest)!r});p.chmod(0o600)\n"
                    "os.replace(p, '/content/public-keys.json')\nprint('KEYS_UPDATED')")
            ok, out = self._client.exec_code(self.session, code, timeout=30, refresh=True)
            if not ok or "KEYS_UPDATED" not in out:
                return {"ok": False, "code": "update_failed"}
        return {"ok": True, "generation": manifest["generation"], "secret": secret,
                "keys": [{k: v for k, v in row.items() if k != "sha256"} for row in manifest["keys"]]}

    def publication(self, action: str) -> dict[str, Any]:
        if action not in ("start", "rotate", "stop"):
            return {"ok": False, "code": "invalid_action"}
        with self.lock:
            if not self.session or self.state["stage"] != "ready":
                return {"ok": False, "code": "not_ready"}
            if (self.state.get("publication") or {}).get("stage") == "starting":
                return {"ok": False, "code": "busy"}
            self.state["publication"] = {"stage": "starting"}
            session, token = self.session, self.epoch
        threading.Thread(target=self._publication_job, args=(action, session, token), daemon=True).start()
        return {"ok": True, "code": "publication_queued"}

    def _publication_job(self, action: str, session: str, token: int) -> None:
        try:
            sources = {"publication.py": VM_DIR / "publication.py", "public_gateway.py": VM_DIR / "public_gateway.py",
                       "credentials.py": PACKAGE_DIR / "credentials.py", "runtime_artifacts.py": PACKAGE_DIR / "runtime_artifacts.py",
                       "runtime-artifacts.json": PACKAGE_DIR / "data/runtime-artifacts.json"}
            with self._public_key_lock:
                sync_payloads(self._client, session, sources)
            code = ("import subprocess\np=subprocess.run(['python3','/content/publication.py',"
                    f"{action!r}],capture_output=True,text=True,timeout=180)\nprint(p.stdout)")
            ok, out = self._client.exec_code(session, code, timeout=190)
            result = next((json.loads(line[12:]) for line in out.splitlines() if line.startswith("PUBLICATION ")), None)
            if not ok or result is None:
                raise RuntimeError("Public gateway did not report a result")
            with self.lock:
                if self.epoch == token:
                    self.state["publication"] = result
            self.journal.record(self.operation_id, "publication", action=action, stage=result["stage"])
        except Exception as exc:
            with self.lock:
                if self.epoch == token:
                    self.state["publication"] = {"stage": "failed", "error": str(exc)}

    def _cu_totals(self) -> dict[str, float | None]:
        summary = self.ledger.summary()
        if self.charge_started and self.ledger.has_open and not self.ledger.stale:
            # One VM may span several billing segments in a legacy ledger.
            # Derive the elapsed guard independently, never bill an interval twice.
            summary["session_hours"] = max(
                summary["session_hours"], round((time.time() - self.charge_started) / 3600, 3)
            )
        initial = self.settings.budget_start_balance_cu
        if initial is None:
            return summary
        balance = self.state.get("balance") or {}
        cu = balance.get("cu")
        if cu is None or time.time() - (balance.get("checked_at") or 0) > 3 * BALANCE_EVERY_S:
            return {**summary, "cu_used": None, "cu_left": None}
        used = max(0.0, initial - float(cu))
        return {**summary, "cu_used": round(used, 3), "cu_left": round(max(0.0, self.budget_cu - used), 2)}

    def _refresh_money(self) -> None:
        with self.lock:
            self.state.update(self._cu_totals(), budget_start_balance_cu=self.settings.budget_start_balance_cu)

    # ---- public API contract --------------------------------------------- #

    def _idle_now(self, now: float) -> float | None:
        # Continuous service treats local limits as estimates. Do not synthesize activity.
        if self.settings.keep_warm or self.settings.continuous:
            return None
        if self.active_requests:
            return 0.0
        policy = self.state.get("idle_policy")
        if policy == "off":
            return None
        last = self.last_activity
        if policy == "server":
            last = max(last, self.server_last_request)
        return now - last

    def _in_use(self, now: float) -> bool:
        if self.active_requests:
            return True
        last = self.last_activity
        if self.state.get("idle_policy") == "server":
            last = max(last, self.server_last_request)
        return now - last < self.idle_stop_min * 60

    def status(self) -> dict[str, Any]:
        self._refresh_money()
        with self.lock:
            op = self.ledger.open_entry
            if self.state["stage"] == "ready" and op is not None:
                idle = self._idle_now(time.time())
                self.state["idle_left_s"] = (
                    None if idle is None else int(max(0, self.idle_stop_min * 60 - idle))
                )
            st = json.loads(json.dumps(self.state))
            st["renewal"] = ({k: self.renewal[k] for k in ("attempt", "retry_at", "phase", "recipe")}
                             if self.renewal else None)
            st["ledger_open"] = op is not None
            st["coupling"] = self.coupling
            st["downing"] = self.downing
            st["session_cu"] = (round(self.ledger.cost_until(op, self.ledger.billed_until(op)), 3)
                                if op and op.get("cu_per_hour") is not None else None)
        st["endpoint"]["key"] = bool(st["endpoint"].get("key"))
        st["local_key"] = self.local_key
        st["tunnel"] = tunnel_view(st)
        st["log_tail"] = list(self.log)[-200:]
        st["colab"] = self.colab.snapshot()
        st["hf"] = self._hf_present()
        st["ledger"] = self.ledger.recent_entries(12)
        st["allocation"] = self.allocation
        st["operation_id"] = self.operation_id
        st["events"] = self.journal.recent()
        st["active_requests"] = self.active_requests
        st["lifecycle"] = {
            "allocation": "allocated" if self.allocation else "none",
            "runtime": st["stage"],
            "transport": "connected" if st.get("link", {}).get("ok") else "disconnected",
            "publication": (st.get("publication") or {}).get("stage", "disabled"),
        }
        return st

    def inference_snapshot(self) -> dict[str, Any]:
        """Only fields needed to route an inference call. No ledger or filesystem I/O."""
        with self.lock:
            return {
                "stage": self.state["stage"],
                "live_model": self.state.get("live_model"),
                "runtime_configuration": dict(self.state.get("runtime_configuration") or {}),
            }

    def _profile_id(self, recipe: dict[str, Any]) -> str:
        """Identity of the normalized request, independent of the VM lifetime."""
        source = {
            "recipe": recipe["id"],
            "env": {k: str(v) for k, v in recipe["env"].items()},
            "transport": self.settings.transport,
            "public": self.settings.public_tunnel or self.settings.transport == "cloudflare",
        }
        # Include inherited engine knobs actually exported by the worker. Never
        # include credentials, the session identity or this digest itself.
        inherited = {
            name: os.environ[name]
            for name in set(registry.VM_EXTRA).union(recipe["env"])
            if name in os.environ and name not in recipe.get("overrides", {})
            and name not in {"COLLABOSM_PROFILE_ID", "COLLABOSM_TRANSPORT", "COLLABOSM_PUBLIC_TUNNEL",
                             "TUNNEL_TOKEN", "PUBLIC_URL", "SESSION"}
            and str(recipe["env"].get(name)) != os.environ[name]
        }
        if inherited:
            source["inherited"] = inherited
        if recipe["env"].get("ENGINE") == "basalt-qwen4":
            selection = self.state_dir / "use-basalt-local.json"
            with contextlib.suppress(FileNotFoundError):
                source["selection"] = hashlib.sha256(selection.read_bytes()).hexdigest()
        payload = json.dumps(source, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    def select(
        self,
        recipe_id: str | None,
        confirm: bool = False,
        overrides: dict[str, Any] | None = None,
        replace_endpoint: str | None = None,
        force_restart: bool = False,
        _renew: dict | None = None,
    ) -> dict[str, Any]:
        base_recipe = next((r for r in self.recipes if r["id"] == recipe_id), None)
        if base_recipe is None:
            return {"ok": False, "code": "unknown_recipe"}
        try:
            env_overrides = registry.normalize_overrides(base_recipe, overrides)
        except (TypeError, ValueError) as exc:
            return {"ok": False, "code": "error", "err": f"invalid runtime overrides: {exc}"}
        recipe = dict(base_recipe)
        recipe["env"] = dict(base_recipe.get("env") or {}, **env_overrides)
        if recipe["env"].get("ENGINE") == "basalt-qwen4":
            # Preserve the canonical profile, including omitted defaults, but pass
            # explicit defaults to the worker if its environment could shadow them.
            env_overrides = registry.normalize_overrides(base_recipe, overrides, inherited=dict(os.environ))
        recipe["overrides"] = env_overrides
        recipe["requested_settings"] = dict(overrides or {})

        colab = self.colab.settled(15)
        with self.lock:
            if _renew is not None and (self.renewal is not _renew or not self.settings.continuous or self._stop_event.is_set()):
                return {"ok": False, "code": "cancelled"}
            stage = self.state["stage"]
            if stage == "attached":
                return {"ok": False, "code": "attached", "base": self.external}
            try:
                profile = recipe["profile_id"] = self._profile_id(recipe)
            except OSError:
                return {"ok": False, "code": "error", "err": "runtime selection unreadable"}
            if (
                confirm and not force_restart and not replace_endpoint and not self.downing
                and stage in ("requesting", "uploading", "bootstrapping", "loading")
                and (self.job_recipe or {}).get("profile_id") == profile and not self.stop_wanted
            ):
                return {"ok": True, "code": "in_progress", "recipe": recipe["id"],
                        "operation_id": self.operation_id}
            if (
                stage in ("requesting", "uploading", "bootstrapping", "loading", "stopping", "runtime_stopping")
                or self.coupling
                or self.downing
                or (self.state.get("publication") or {}).get("stage") == "starting"
            ):
                return {"ok": False, "code": "busy", "stage": "stopping" if self.downing else stage}
            # A local monitor may fail while the remote bootstrap is healthy.
            # Let the worker reconcile the exact VM profile under its own lock.
            resume = bool(
                not force_restart and self.allocation and stage in ("failed", "idle", "runtime_stopped")
                and self.allocation.get("requested_profile") == profile
                and self.known_endpoint and self.known_endpoint == self.allocation.get("endpoint")
                and self.session == self.allocation.get("session")
            )
            recipe["restart_runtime"] = bool(self.allocation) and not resume
            allocated_recipe = next((r for r in self.recipes if r["id"] == (self.allocation or {}).get("recipe")), None)
            different_gpu = bool(allocated_recipe and allocated_recipe["gpu"] != recipe["gpu"])
            if replace_endpoint and (not different_gpu or replace_endpoint != (self.allocation or {}).get("endpoint")
                                     or replace_endpoint != self.known_endpoint):
                return {"ok": False, "code": "allocation_changed"}
            if different_gpu and not replace_endpoint:
                return {"ok": False, "code": "allocation_hardware_mismatch", "card": allocated_recipe["card"]}
            if self.allocation and (
                (self.known_endpoint and self.allocation.get("endpoint") != self.known_endpoint)
                or (self.session and self.allocation.get("session") != self.session)
            ):
                return {"ok": False, "code": "allocation_changed"}
            if self.ledger.has_open and self.ledger.stale:
                return {"ok": False, "code": "stale_ledger"}
            live = self.state.get("runtime_configuration") or {}
            matches = bool(
                not force_restart and not different_gpu and stage == "ready"
                and self.known_endpoint and self.allocation
                and self.known_endpoint == self.allocation.get("endpoint")
                and self.session == self.allocation.get("session")
                and self.state.get("selected") == recipe_id
                and live.get("COLLABOSM_PROFILE_ID") == profile
            )
            reuse_runtime = bool(
                matches and self.state.get("link", {}).get("ok") and self.state["endpoint"].get("key")
                and self.state["endpoint"].get("base")
            )
            if matches and not reuse_runtime:
                recipe["restart_runtime"] = False
                if confirm:
                    self.state["confirm"] = None
                    threading.Thread(target=self.couple, args=("rediscover",), daemon=True).start()
                    return {"ok": True, "code": "reconnecting", "recipe": recipe_id, "reuse_allocation": True}
            if reuse_runtime and confirm:
                self.state["confirm"] = None
                return {"ok": True, "code": "already_ready", "recipe": recipe_id,
                        "reuse_allocation": True, "reuse_runtime": True}
            if confirm and self.active_requests and self.allocation:
                return {"ok": False, "code": "busy", "stage": stage, "active_requests": self.active_requests}
            if not recipe["runnable"]:
                return {"ok": False, "code": "placeholder", "recipe": recipe["id"]}
            if recipe.get("gate") == "hf" and not self._hf_present():
                return {"ok": False, "code": "hf_token", "recipe": recipe["id"]}
            if colab["stage"] != "connected":
                return {"ok": False, "code": "colab_setup", "stage": colab["stage"]}
            accelerators = self.state["accelerators"]
            new_allocation = not self.allocation or different_gpu
            if new_allocation and accelerators is not None and recipe["accelerator"] not in accelerators:
                return {"ok": False, "code": "accelerator_unsupported"}

            bal = self.state.get("balance") or {}
            ledger_left = self._cu_totals()["cu_left"]
            if self.settings.continuous:
                ledger_left = bal.get("cu")
                if ledger_left is None and not new_allocation:
                    ledger_left = self.budget_cu
            if ledger_left is None:
                return {"ok": False, "code": "budget_balance_pending"}
            left = min(float(bal["cu"]), ledger_left) if bal.get("cu") is not None else ledger_left
            rate = recipe["cu_per_hour"]
            need = round(rate * ((recipe["eta_min"] + 5) / 60.0), 2) if rate is not None else None
            # A reused VM is already billing. Its remaining allowance is enforced by the budget watcher.
            if left <= 0 or (new_allocation and left < max(3.0, need or 0)):
                return {"ok": False, "code": "budget", "cu_left": round(left, 1), "cu_need": need}

            eff_ctx = (
                recipe["env"].get("BASALT_CONTEXT")
                or recipe["env"].get("LLAMA_CONTEXT")
                or recipe["env"].get("VLLM_CONTEXT")
                or recipe["env"].get("STRATA_CONTEXT")
                or recipe["env"].get("CACHE_SIZE")
                or recipe["env"].get("MAYA_CONTEXT")
            )
            warn = {
                "recipe": recipe["id"],
                "card": recipe["card"],
                "model": recipe["model"],
                "status": recipe["status"],
                "overrides": overrides or {},
                "env_overrides": env_overrides,
                "context": int(eff_ctx) if eff_ctx and str(eff_ctx).isdigit() else None,
                "chat_only": (recipe["facts"].get("responses_api") or {}).get("v") is False,
                "gated": recipe.get("gate") == "hf",
                "rate_measured": bool((recipe["facts"].get("cu_per_hour") or {}).get("measured")),
                "cu_per_hour": recipe["cu_per_hour"],
                "rate_observation": recipe.get("rate_observation"),
                "usd_per_hour": None,
                "eta_min": recipe["eta_min"],
                "cu_estimate": need,
                "budget_cu": self.budget_cu,
                "cu_left": round(left, 2),
                "cu_left_after": round(left - need, 2) if need is not None else None,
                "balance_real": bal.get("cu") is not None,
                "idle_stop_min": self.idle_stop_min,
                "max_session_h": self.max_session_h,
                "reuse_allocation": bool(self.allocation) and not different_gpu,
                "restart_runtime": recipe["restart_runtime"] and not different_gpu and not reuse_runtime,
                "reuse_runtime": reuse_runtime,
                "resume_runtime": resume or (matches and not reuse_runtime),
                "keep_warm": self.settings.keep_warm,
                "replace_endpoint": replace_endpoint,
                "allocation_card": allocated_recipe["card"] if allocated_recipe else None,
            }
            if not confirm:
                self.state["confirm"] = warn
                return {"ok": True, "code": "confirm_required", "warning": warn}
            if self.allocation and not (self.session and self.known_endpoint):
                return {"ok": False, "code": "allocation_changed"}
            if different_gpu:
                recipe["restart_runtime"] = False
                self.state.update(stage="stopping", note=_note("stopping", reason="replace_gpu"), confirm=None)
                self.stop_wanted = True
                self.epoch += 1
                threading.Thread(target=self._do_stop, args=("replace_gpu", 0.0, recipe), daemon=True).start()
                return {"ok": True, "code": "replacing_allocation", "recipe": recipe["id"]}
            # Publish operation identity before another HTTP request can race us.
            if _renew is None:
                self._cancel_renewal()
            self.state.update(stage="requesting", confirm=None)
            self._start_job(recipe)
        return {"ok": True, "code": "started", "recipe": recipe["id"]}

    def cancel(self) -> dict[str, Any]:
        with self.lock:
            self.state["confirm"] = None
        return {"ok": True, "code": "cancelled"}

    def stop(self, reason: str = "manual", expected_endpoint: str | None = None) -> dict[str, Any]:
        with self.lock:
            if expected_endpoint and expected_endpoint != self.known_endpoint:
                return {"ok": False, "code": "allocation_changed"}
            stage = self.state["stage"]
            if stage == "attached":
                self.state.update(
                    stage="idle",
                    progress=0.0,
                    live_model=None,
                    metrics=None,
                    endpoint=dict(NO_ENDPOINT),
                    link=dict(NO_LINK),
                    server=None,
                    machine=None,
                    note=_note("detached"),
                    foot=_note("foot.control"),
                )
                return {"ok": True, "code": "detached"}
            if stage == "stopping":
                return {"ok": True, "code": "already_stopping"}
            if reason == "manual" and self.active_requests:
                return {"ok": False, "code": "busy", "active_requests": self.active_requests}
            if reason == "manual":
                self._cancel_renewal()
                if self.allocation:
                    self.allocation["manual_pause"] = True
                    save_allocation(self.state_dir, self.allocation)
            open_entry = self.ledger.has_open
            ours_live = any(s.get("ours") for s in self.state["billing"].get("sessions") or [])
            if stage in ("idle", "stopped") and not (open_entry or ours_live):
                return {"ok": True, "code": "nothing_to_stop"}
            running_job = stage in ("requesting", "uploading", "bootstrapping", "loading")
            if self.ledger.stale and open_entry and stage in ("idle", "stopped"):
                reason = "stale"
            self.state["stage"] = "stopping"
            self.state["note"] = _note("stopping", reason=reason)
            self.stop_wanted = True
            self.epoch += 1
            job = self._job

        cu = 0.0  # Billing remains open until the exact allocation is confirmed absent.
        if running_job and job is not None:
            job.terminate()
        threading.Thread(target=self._do_stop, args=(reason, cu), daemon=True).start()
        return {"ok": True, "code": "stopping", "reason": reason, "cu": round(cu, 3)}

    def couple(self, why: str = "manual") -> dict[str, Any]:
        colab = self.colab.settled(15)
        with self.lock:
            if self.coupling:
                return {"ok": True, "code": "coupling"}
            stage = self.state["stage"]
            if stage == "attached":
                return {"ok": False, "code": "attached", "base": self.external}
            if colab["stage"] != "connected":
                return {"ok": False, "code": "colab_setup", "stage": colab["stage"]}
            if stage in ("requesting", "uploading", "bootstrapping", "stopping"):
                return {"ok": False, "code": "busy", "stage": stage}
            if stage == "loading" and why != "after_ready":
                return {"ok": False, "code": "busy", "stage": stage}
            self.coupling = True
            token = self.epoch
            before = self.state["note"]
            if stage in ("idle", "stopped", "failed") and why in ("manual", "startup"):
                self.state["note"] = _note("coupling")
        try:
            return self._couple(why, token)
        except Exception as exc:
            self._log(f"!! coupling failed: {exc!r}")
            return {"ok": False, "code": "error", "err": repr(exc)}
        finally:
            with self.lock:
                self.coupling = False
                if (self.state.get("note") or {}).get("k") == "coupling":
                    self.state["note"] = before

    def stop_runtime(self) -> dict[str, Any]:
        """Unload the model while retaining allocation, billing and cached files."""
        with self.lock:
            if not self.allocation:
                return {"ok": False, "code": "no_allocation"}
            if self.state["stage"] == "runtime_stopped":
                return {"ok": True, "code": "runtime_stopped"}
            if self.active_requests:
                return {"ok": False, "code": "busy", "active_requests": self.active_requests}
            if self.state["stage"] not in ("ready", "failed") or self.coupling or (self.state.get("publication") or {}).get("stage") == "starting":
                return {"ok": False, "code": "busy"}
            self.epoch += 1
            token = self.epoch
            self._cancel_renewal()
            self.allocation["manual_pause"] = True
            save_allocation(self.state_dir, self.allocation)
            self.state.update(stage="runtime_stopping", note=_note("runtime.stopping"),
                              endpoint=dict(NO_ENDPOINT), live_model=None)
        threading.Thread(target=self._pause_runtime, args=(token,), daemon=True).start()
        return {"ok": True, "code": "runtime_stopping", "allocation_preserved": True}

    def _pause_runtime(self, token: int) -> None:
        ok = self._stop_runtime_owned()
        with self.lock:
            if self.epoch != token:
                return
            self.state.update(stage="runtime_stopped" if ok else "failed",
                              note=_note("runtime.stopped" if ok else "fail.runtime_stop"),
                              metrics=None, link=dict(NO_LINK))
        self.journal.record(self.operation_id, "runtime_paused", ok=ok, session=self.session)

    # ---- HTTP layer helpers ---------------------------------------------- #

    def recovering(self) -> bool:
        with self.lock:
            return bool(self.settings.continuous and not self._stop_event.is_set() and not self.stop_wanted
                        and (self.renewal or (self.state["stage"] == "ready" and self.allocation
                                              and self.state["link"].get("ok") is False)))

    def backend_base(self) -> str | None:
        with self.lock:
            stage = self.state["stage"]
            base = self.state["endpoint"].get("base")
        if self.external and stage == "attached":
            return root_of(self.external)
        return root_of(base) if stage == "ready" and base else None

    def api_key(self) -> str | None:
        with self.lock:
            return self.state["endpoint"].get("key")

    def reveal_key(self) -> dict[str, Any]:
        with self.lock:
            stage = self.state["stage"]
            ep = dict(self.state["endpoint"])
        if stage not in ("ready", "attached") or not ep.get("key"):
            return {"ok": False, "code": "no_key"}
        return {"ok": True, "code": "key", "key": ep["key"], "base": ep.get("base")}

    def note_outgoing_model(self, model: str | None) -> None:
        with self.lock:
            self.state["outgoing_model"] = model
            self.last_activity = time.time()

    def note_metrics(self, metrics: dict[str, Any], epoch: int | None = None) -> None:
        with self.lock:
            if epoch is not None and epoch != self.epoch:
                return
            self.state["metrics"] = dict(metrics, via="app")

    def touch(self) -> None:
        self.last_activity = time.time()

    def request_started(self) -> None:
        with self.lock:
            self.active_requests += 1
            self.last_activity = time.time()

    def request_finished(self) -> None:
        with self.lock:
            self.active_requests = max(0, self.active_requests - 1)
            self.last_activity = time.time()

    # ---- Colab auth actions ---------------------------------------------- #

    def colab_install(self) -> dict[str, Any]:
        return self.colab.install()

    def colab_connect(self) -> dict[str, Any]:
        return self.colab.connect()

    def colab_cancel(self) -> dict[str, Any]:
        return self.colab.cancel()

    def colab_check(self) -> dict[str, Any]:
        return self.colab.check()

    def colab_disconnect(self) -> dict[str, Any]:
        with self.lock:
            stage = self.state["stage"]
            billing = (
                stage in ("requesting", "uploading", "bootstrapping", "loading", "ready", "stopping")
                or self.ledger.has_open
                or self.downing
                or any(s.get("ours") for s in self.state["billing"].get("sessions") or [])
            )
        if billing:
            return {"ok": False, "code": "colab_stop_first"}
        return self.colab.disconnect()

    # ---- provisioning lifecycle ------------------------------------------ #

    def _start_job(self, recipe: dict[str, Any]) -> None:
        with self.lock:
            if self.allocation and self.allocation.pop("manual_pause", False):
                save_allocation(self.state_dir, self.allocation)
            self.operation_id = uuid.uuid4().hex
            self.operation_created_endpoint = None
            self.worker_ready = False
            recipe["overrides"] = dict(recipe.get("overrides") or {}, COLLABOSM_PROFILE_ID=recipe.get("profile_id") or self._profile_id(recipe),
                                       COLLABOSM_TRANSPORT=self.settings.transport,
                                       COLLABOSM_PUBLIC_TUNNEL="1" if self.settings.public_tunnel or self.settings.transport == "cloudflare" else "0")
            self.journal.record(self.operation_id, "requested", recipe=recipe["id"], session=self.session,
                                runtime_overrides=recipe.get("overrides") or {})
            self.epoch += 1
            self.job_recipe = recipe
            self.job_started = time.time()
            self.stage_started = time.time()
            self.stop_wanted = False
            self.started_here = True
            if not self.charge_started:
                self.charge_started = float((self.ledger.open_entry or {}).get("start") or time.time())
            self.last_activity = time.time()
            self.state.update(
                stage="requesting",
                progress=0.0,
                note=_note("stage.requesting"),
                adopted=False,
                vm=None,
                selected=recipe["id"],
                live_model=None,
                metrics=None,
                confirm=None,
                endpoint=dict(NO_ENDPOINT),
                link=dict(NO_LINK),
                foot=_note("foot.billing", card=recipe["card"], cuph=recipe["cu_per_hour"]),
            )
        self._balance_soon()
        threading.Thread(target=self._beat, daemon=True).start()
        threading.Thread(target=self._run_job, args=(recipe,), daemon=True).start()

    def _run_job(self, recipe: dict[str, Any]) -> None:
        if recipe.get("restart_runtime") and not self._stop_runtime_owned():
            self._fail(_note("fail.runtime_stop"), "Could not confirm the previous runtime stopped; VM preserved")
            return
        try:
            job, cmd = self._launcher.launch_up(
                session=self.session, recipe=recipe, recipes_file=self.settings.recipes_file
            )
            with self.lock:
                self.state["cli"]["command"] = cmd
        except Exception as exc:
            self._fail(_note("fail.spawn", err=repr(exc)), f"could not launch: {exc!r}", vm_possible=False)
            return

        self._job = job
        try:
            for raw in job.lines():
                self._absorb(_sanitize(str(raw)))
            rc = job.wait()
        except Exception as exc:
            self._job = None
            job.terminate()
            self._fail(_note("fail.read", err=repr(exc)), f"reading the job log failed: {exc!r}")
            return
        self._job = None

        if self.stop_wanted:
            return
        if rc == 0 and self.worker_ready:
            self._after_ready()
            return
        if rc == 0:
            self._fail(_note("fail.noready"), "up exited 0 without READY")
            return
        if rc == 5:
            self.colab.check()
        self._fail(_note("fail.exit", rc=rc), f"up exited {rc}")

    def _after_ready(self) -> None:
        with self.lock:
            self.state["endpoint"]["key_pending"] = True
        r = self.couple("after_ready")
        with self.lock:
            self.state["endpoint"]["key_pending"] = False
        if r.get("code") != "coupled":
            self._fail(_note("fail.couple", code=r.get("code")), "Runtime started; authenticated gateway check failed")

    def _stop_runtime_owned(self) -> bool:
        if not self.session or not self.known_endpoint:
            return False
        owned = bool((self.allocation or {}).get("owned") or self.journal.owns_endpoint(self.known_endpoint))
        code = """import os,json,pathlib,signal,time,urllib.request
receipt=pathlib.Path('/content/.runtime-process.json')
pids=[]
if receipt.exists():
    rec=json.loads(receipt.read_text()); pid=int(rec['pid'])
    try:
        if pathlib.Path(f'/proc/{pid}/stat').read_text().split()[21]==rec['start_ticks']: pids.append(pid)
    except OSError: pass
elif OWNED:
    for entry in pathlib.Path('/proc').iterdir():
        if not entry.name.isdigit(): continue
        try:
            if os.readlink(entry/'exe') == '/content/llama/bin/llama-server': pids.append(int(entry.name))
        except OSError: pass
bootstrap=pathlib.Path('/content/.collabosm-bootstrap.json')
if bootstrap.exists():
    rec=json.loads(bootstrap.read_text()); pid=int(rec['pid'])
    try:
        if pathlib.Path(f'/proc/{pid}/stat').read_text().split()[21]==rec['start_ticks']: pids.append(pid)
    except OSError: pass
if pids:
    identities={pid:pathlib.Path(f'/proc/{pid}/stat').read_text().split()[21] for pid in pids}
    # The bootstrap is a private session leader; its group includes engine workers.
    groups=set()
    for pid in pids:
        try:
            if os.getpgid(pid)==pid: groups.add(pid)
        except ProcessLookupError: pass
    for group in groups: os.killpg(group,signal.SIGTERM)
    for pid in pids:
        try: os.kill(pid,signal.SIGTERM)
        except ProcessLookupError: pass
    time.sleep(2)
    for pid in pids:
        try:
            if pathlib.Path(f'/proc/{pid}/stat').read_text().split()[21]==identities[pid]:
                if pid in groups: os.killpg(pid,signal.SIGKILL)
                else: os.kill(pid,signal.SIGKILL)
        except OSError: pass
healthy=False
try:
    healthy=urllib.request.urlopen('http://127.0.0.1:8090/health',timeout=2).status==200
except Exception: pass
if healthy: print('RUNTIME_IDENTITY_MISSING_OR_STILL_RUNNING')
else:
    for name in ('STATUS','endpoint.json','.collabosm-bootstrap.json','.runtime-process.json'):
        pathlib.Path('/content',name).unlink(missing_ok=True)
    print('RUNTIME_STOPPED')
"""
        ok, output = self._client.exec_code(self.session, f"OWNED={owned!r}\n" + code, timeout=30)
        self.journal.record(self.operation_id, "runtime_stop", ok=ok and "RUNTIME_STOPPED" in output)
        return ok and "RUNTIME_STOPPED" in output

    def _run_down(self) -> bool:
        ep = self.known_endpoint if self.known_endpoint and ENDPOINT_ID.match(self.known_endpoint) else None
        lines: list[str] = []
        if not self.session or not ep or (self.allocation and (
            self.allocation.get("endpoint") != ep or self.allocation.get("session") != self.session
        )):
            self._log("!! No unambiguous allocation identity; refusing shutdown")
            return False
        self._client.stop_session(self.session, ep, on_line=lines.append)
        for line in lines[-8:]:
            self._log(line)
        sessions, _raw, _signin = self._client.list_sessions()
        return sessions is not None and all(s.get("endpoint") and s["endpoint"] != ep for s in sessions)

    def _let_go(self) -> None:
        self.epoch += 1
        self.started_here = False
        self.charge_started = 0.0
        self.no_adopt_until = time.time() + NO_ADOPT_AFTER_STOP_S
        self.state.update(
            adopted=False,
            endpoint=dict(NO_ENDPOINT),
            link=dict(NO_LINK),
            server=None,
            machine=None,
            machine_source=None,
            vm=None,
            idle_policy="frontend",
            live_model=None,
            keepalive=dict(NO_HOLD),
            heartbeat=dict(NO_BEAT),
        )

    def _do_stop(self, reason: str, cu: float, replacement: dict[str, Any] | None = None) -> None:
        if not self._run_down():
            with self.lock:
                self.state.update(stage="failed", note=_note("stop.failed"))
            self.journal.record(self.operation_id, "stop_failed", endpoint=self.known_endpoint)
            return
        cu = self.ledger.close_session(reason)
        (self.state_dir / "allocation.json").unlink(missing_ok=True)
        self._ssh.close()
        with self.lock:
            self.allocation = None
            self.session = ""
            self.known_endpoint = None
            self._let_go()
            self.journal.record(self.operation_id, "allocation_released", reason=reason)
            self.state.update(
                stage="requesting" if replacement else "stopped",
                progress=0.0,
                note=_note("stopped", reason=reason, cu=round(cu, 2)),
                foot=_note("foot.stopped", reason=reason),
            )
        self._refresh_money()
        if replacement:
            self._start_job(replacement)
            return
        self._probe_sessions()
        self._balance_soon()

    def _fail(self, note: dict[str, Any], why: str, vm_possible: bool = True, *, during_start: bool = True) -> None:
        if not vm_possible and not self.allocation:
            self.ledger.close_session("not_allocated")
        with self.lock:
            release = bool(during_start and vm_possible and self.settings.on_start_failure == "release_created"
                           and self.known_endpoint and self.known_endpoint == self.operation_created_endpoint
                           and self.known_endpoint == (self.allocation or {}).get("endpoint"))
            note["a"]["autostop"] = "running" if release else "preserved"
            self.state.update(
                stage="stopping" if release else "failed",
                note=note,
                metrics=None,
                foot=_note("foot.preserved"),
            )
        self.journal.record(self.operation_id, "failed", allocation_preserved=not release, reason=why)
        self._log("!! " + why)
        self._refresh_money()
        if not release:
            return
        self._do_stop("start_failed", 0.0)

    def _vm_gone(self, token: int | None = None) -> None:
        with self.lock:
            if token is not None and token != self.epoch:
                return
            if self.state["stage"] == "stopping":
                return
            if (self.settings.continuous and self.allocation and self.allocation.get("owned")
                    and not self.stop_wanted and not self.allocation.get("manual_pause")
                    and self.state["stage"] not in ("runtime_stopping", "runtime_stopped")):
                self._queue_renewal()
            self.absent_since = None
            cu = self.ledger.close_session("vm_gone")
            self.allocation = None
            self.session = ""
            self.known_endpoint = None
            (self.state_dir / "allocation.json").unlink(missing_ok=True)
            self._let_go()
            self.state.update(
                stage="stopped",
                progress=0.0,
                note=_note("vm.gone", cu=round(cu, 2)),
                foot=_note("foot.stopped", reason="vm_gone"),
            )
        self._log(f"[fe] our session is gone -- billing closed at {cu:.2f} CU")
        self._refresh_money()

    def _run_down_marked(self) -> None:
        with self.lock:
            self.downing = True
        try:
            self._run_down()
        finally:
            with self.lock:
                self.downing = False

    # ---- coupling & discovery -------------------------------------------- #

    def _discover(self) -> dict[str, Any]:
        found: dict[str, Any] = {}
        text = self._client.fetch_file(self.session, "/content/endpoint.json")
        if text:
            try:
                ep = json.loads(text)
                found.update(url=ep.get("url"), key=ep.get("key"), port=ep.get("port"),
                             stage="ready", recipe=ep.get("recipe"), publication=ep.get("publication"),
                             runtime_config=ep.get("runtime_config"))
            except ValueError:
                pass
        if not found.get("url") or not found.get("key"):
            status_txt = self._client.fetch_file(self.session, "/content/STATUS") or ""
            m = re.search(r"stage=(\S+)", status_txt)
            found["stage"] = m.group(1) if m else (status_txt.strip()[:60] or None)
            u = re.search(r"url=(\S+)", status_txt)
            if u:
                found["url"] = u.group(1)
            if found.get("url") and not found.get("key"):
                found["key"] = (self._client.fetch_file(self.session, "/content/api-key.txt") or "").strip() or None
        return found

    def _vm_stage_now(self) -> str | None:
        m = re.search(r"stage=(\S+)", self._client.fetch_file(self.session, "/content/STATUS") or "")
        return m.group(1) if m else None

    def _recipe_for(
        self, ours: dict[str, Any] | None, server: dict[str, Any] | None, hint: str | None = None
    ) -> dict[str, Any]:
        named = (server or {}).get("recipe") or hint or (self.allocation or {}).get("recipe")
        found = next((r for r in self.recipes if r["id"] == named), None)
        if found:
            return found
        runnable = [r for r in self.recipes if r["runnable"]]
        total = ((((server or {}).get("machine") or {}).get("gpu")) or {}).get("total_mib")
        if total:
            fits = [r for r in runnable if r["vram_gb"] * 1024 * 0.9 <= total]
            if fits:
                return max(fits, key=lambda r: r["vram_gb"])
        endpoint = ((ours or {}).get("endpoint") or "").lower()
        hardware = ((ours or {}).get("hardware") or "").upper()
        if hardware == "A100" and endpoint:
            want = (lambda r: r.get("shape") == "hm") if "-hm-" in endpoint else (lambda r: r["vram_gb"] == 40)
            return next((r for r in runnable if want(r)), runnable[0])
        return runnable[0]

    def _ensure_charge(
        self, ours: dict[str, Any] | None, server: dict[str, Any] | None, token: int | None = None
    ) -> dict[str, Any] | None:
        machine = (server or {}).get("machine") or {}
        age = float(min(machine.get("uptime_s") or (server or {}).get("uptime_s") or 0, 24 * 3600))
        source = "vm_uptime" if machine.get("uptime_s") else ("server_uptime" if age else "adoption")
        recipe = self._recipe_for(ours, server)
        with self.lock:
            if token is not None and token != self.epoch:
                return None
            ep = self.known_endpoint
        self.ledger.adopt_or_refresh(
            recipe_id=recipe["id"],
            cu_per_hour=recipe["cu_per_hour"],
            age_s=age,
            source=source,
            endpoint=ep,
        )
        with self.lock:
            if token is not None and token != self.epoch:
                return None
            opened = float((self.ledger.open_entry or {}).get("start") or time.time())
            created = self.journal.allocation_started_at(self.session, ep) if ep else None
            self.charge_started = min(self.charge_started or opened, opened, created or opened)
        return recipe

    def _learn_endpoint(self, ep: str | None) -> None:
        if not ep or not ENDPOINT_ID.match(ep):
            return
        with self.lock:
            self.known_endpoint = ep
        self.ledger.set_endpoint(ep)

    def _runtime_health(self, url: str) -> tuple[int, float | None]:
        code, body, latency = self._http_get(url + "/health", None, 10.0)
        if code == 200 and isinstance(body, dict) and body.get("service") == "basalt" and body.get("loaded") is not True:
            return 503, latency
        return code, latency

    def _couple(self, why: str, token: int | None = None) -> dict[str, Any]:
        sessions = self._probe_sessions()
        if sessions is None:
            return {"ok": False, "code": "probe_failed"}
        ours = next((s for s in sessions if s.get("ours")), None)
        with self.lock:
            stage = self.state["stage"]
            gone = self.absent_since is not None and time.time() - self.absent_since >= GONE_AFTER_S
            open_entry = self.ledger.has_open
        if ours is None:
            if gone and self.allocation:
                self._vm_gone(token)
                return {"ok": False, "code": "not_live"}
            if gone and stage == "ready":
                self._vm_gone(token)
            elif gone and open_entry and stage in ("idle", "stopped", "failed"):
                with self.lock:
                    if token is not None and token != self.epoch:
                        return {"ok": False, "code": "not_live"}
                    reason = "stale" if self.ledger.stale else "vm_gone"
                cu = self.ledger.close_session(reason)
                self._log(f"[fe] Colab lists no box on {self.session}: closed ledger at {cu:.2f} CU")
                self._refresh_money()
            return {"ok": False, "code": "not_live"}
        if why in ("probe", "startup") and time.time() < self.no_adopt_until:
            return {"ok": False, "code": "cooling"}
        if why == "startup" and self._recover_stale_ssh:
            self._recover_stale_ssh = False
            if self.allocation and ours.get("name") == self.session and ours.get("endpoint") == self.known_endpoint:
                self._ssh.ensure(self.session, self.known_endpoint, recover_stale=True)
        if ours.get("name") != self.session:
            self._keep_alive(ping=False)
        found = self._discover()
        with self.lock:
            self.state["publication"] = found.get("publication")
            self.state["runtime_configuration"] = found.get("runtime_config")
        if self.settings.transport == "ssh" and self.known_endpoint and self.session:
            found["public_url"] = found.get("url")
            found["url"] = self._ssh.ensure(self.session, self.known_endpoint, int(found.get("port") or 8090))
        url, key = (found.get("url") or "").rstrip("/"), found.get("key")
        code, ms = 0, None
        if url and key:
            code, ms = self._runtime_health(url)
        if code != 200:
            vm_stage = found.get("stage")
            if url and key and vm_stage == "ready":
                vm_stage = self._vm_stage_now() or vm_stage
            if url and key:
                with self.lock:
                    if self.state["stage"] == "ready" and (token is None or token == self.epoch):
                        self.state["endpoint"].update(base=url + "/v1", key=key, key_pending=False)
            self._note_vm(ours, vm_stage, token=token)
            return {
                "ok": False,
                "code": "unreachable" if url and key else "not_ready",
                "stage": vm_stage,
            }
        mcode, models, _ = self._http_get(url + "/v1/models", key, 10.0)
        ids = [m.get("id") for m in (models or {}).get("data") or []] if mcode == 200 else []
        if mcode != 200 or not ids:
            return {"ok": False, "code": "authentication_failed" if mcode in (401, 403) else "models_failed"}
        scode, server, _ = self._http_get(url + "/v1/status", key, 15.0)
        server = server if scode == 200 and isinstance(server, dict) else None
        if server is not None and not server.get("recipe") and found.get("recipe"):
            server["recipe"] = found["recipe"]
        if not self._take_charge(ours, url, key, ids, server, ms, why, token):
            return {"ok": False, "code": "superseded"}
        return {"ok": True, "code": "coupled", "url": url}

    def _note_vm(self, ours: dict[str, Any], vm_stage: str | None, token: int | None = None) -> None:
        if self._ensure_charge(ours, None, token) is None:
            return
        with self.lock:
            self.state["vm"] = {"session": ours["name"], "hardware": ours["hardware"], "stage": vm_stage}
            if self.state["stage"] == "ready":
                self.state["link"]["ok"] = False
                self.state["note"] = _note("link.down", stage=vm_stage or "?")
            elif self.state["stage"] in ("idle", "stopped", "failed"):
                self.state["note"] = _note("vm.live", session=ours["name"], stage=vm_stage or "?")

    def _take_charge(
        self,
        ours: dict[str, Any],
        url: str,
        key: str,
        ids: list[str],
        server: dict[str, Any] | None,
        ms: float | None,
        why: str,
        token: int | None = None,
    ) -> bool:
        recipe = self._ensure_charge(ours, server, token)
        if recipe is None:
            return False
        now = time.time()
        with self.lock:
            if token is not None and token != self.epoch:
                return False
            if self.renewal:
                self.state["restored_at"] = now
                self._cancel_renewal()
            old = self.state["endpoint"].get("base")
            adopted = not self.started_here
            moved = bool(old) and old != url + "/v1"
            self.state.update(
                stage="ready",
                progress=100.0,
                selected=recipe["id"],
                live_model=(ids[0] if ids else recipe["model"]),
                adopted=adopted,
                vm=None,
                confirm=None,
                endpoint={"base": url + "/v1", "key": key, "key_pending": False},
                link=dict(
                    NO_LINK,
                    ok=True,
                    latency_ms=round(ms) if ms else None,
                    checked_at=now,
                    code=200,
                    ok_at=now,
                ),
            )
            if moved:
                self.state["note"] = _note("link.moved")
            elif adopted:
                self.state["note"] = _note("coupled", session=ours["name"])
            else:
                self.state["note"] = _note("ready")
            if adopted:
                self.state["foot"] = _note("foot.adopted", session=ours["name"], card=recipe["card"])
            if why != "rediscover":
                self.last_activity = max(self.last_activity, now)
        self._absorb_server(server, url)
        if why != "rediscover":
            self._balance_soon()
        if moved and old:
            self._log(f"[fe] tunnel moved: {root_of(old)} -> {url}")
        self._log(f"[fe] coupled to {url} ({'adopted' if adopted else why})")
        return True

    def _absorb_server(self, server: dict[str, Any] | None, root: str) -> None:
        now = time.time()
        machine = (server or {}).get("machine")
        local = _local_machine(self.state_dir) if self.external and not machine and root and _is_loopback(root) else None
        with self.lock:
            if server is not None:
                self.state["server"], self.state["server_at"] = server, now
            if machine:
                self.state.update(machine=machine, machine_at=now, machine_source="server")
            elif local:
                self.state.update(machine=local, machine_at=now, machine_source="local")

            lt = (server or {}).get("last_timings") or {}
            cur = self.state.get("metrics") or {}
            lt_total = (lt.get("prompt_n") or 0) + (lt.get("cache_n") or 0)
            seen = (
                cur.get("via") == "app"
                and lt.get("at")
                and cur.get("predicted_n") == lt.get("predicted_n")
                and (cur.get("prompt_n") == lt.get("prompt_n") or cur.get("prompt_total") == lt_total)
                and abs(float(cur.get("at") or 0) - float(lt["at"])) < 60
            )
            if seen and (cur.get("prefill") is None or cur.get("decode") is None):
                self.state["metrics"] = dict(
                    cur,
                    source="server",
                    prefill=lt.get("prompt_per_second"),
                    decode=lt.get("predicted_per_second"),
                    cache_n=lt.get("cache_n"),
                    prompt_total=lt_total,
                )
            elif lt.get("at") and not seen and float(lt["at"]) > float(cur.get("at") or 0) - 2:
                p_n, c_n = lt.get("prompt_n") or 0, lt.get("cache_n") or 0
                ms = (lt.get("prompt_ms") or 0) + (lt.get("predicted_ms") or 0)
                self.state["metrics"] = {
                    "at": float(lt["at"]),
                    "source": "server",
                    "via": "direct",
                    "ttft_s": None,
                    "total_s": round(ms / 1000.0, 2) if ms else None,
                    "prefill": lt.get("prompt_per_second"),
                    "decode": lt.get("predicted_per_second"),
                    "prompt_n": p_n,
                    "prompt_total": p_n + c_n,
                    "cache_n": c_n,
                    "predicted_n": lt.get("predicted_n"),
                }

            act = (server or {}).get("activity")
            if act is not None:
                self.state["idle_policy"] = "server"
                last = act.get("last_request_at") or 0
                if act.get("in_flight"):
                    last = now
                self.server_last_request = max(self.server_last_request, float(last))
            elif server is not None and self.state["stage"] == "ready":
                self.state["idle_policy"] = "off" if self.state.get("adopted") else "frontend"

    # ---- log parsing ----------------------------------------------------- #

    def _log(self, line: str) -> None:
        with self.lock:
            self.log.append(redact(line.rstrip()))

    def _set_stage(self, stage: str, note: dict[str, Any] | None = None) -> None:
        with self.lock:
            cur = self.state["stage"]
            if cur in ("stopping", "stopped", "failed"):
                return
            if cur == "ready" and stage != "ready":
                return
            if cur in STAGE_ORDER and stage in STAGE_ORDER and STAGE_ORDER.index(stage) < STAGE_ORDER.index(cur):
                return
            if cur != stage:
                self.stage_started = time.time()
                self.journal.record(self.operation_id, "stage", stage=stage)
            floor = STAGE_SPAN.get(stage, (100.0, 100.0))[0]
            self.state["stage"] = stage
            self.state["progress"] = max(self.state["progress"], floor)
            if note:
                self.state["note"] = note

    def _absorb(self, raw: str) -> None:
        line = raw.strip()
        if not line:
            return
        if line.startswith(EVENT_MARK):
            event = json.loads(line[len(EVENT_MARK):])
            if event.get("type") == "allocation":
                event["owned"] = bool(event.get("created") or self.journal.owns_endpoint(event["endpoint"]))
                if (self.job_recipe or {}).get("profile_id"):
                    event["requested_profile"] = self.job_recipe["profile_id"]
                    event["requested_settings"] = self.job_recipe.get("requested_settings", {})
                self.absent_since = None
                self.allocation = event
                self.session = event["session"]
                save_allocation(self.state_dir, event)
                if self.job_recipe:
                    self.ledger.open_session(self.job_recipe["id"], self.job_recipe["cu_per_hour"])
                self._learn_endpoint(event["endpoint"])
                if event.get("created"):
                    self.operation_created_endpoint = event["endpoint"]
                self.journal.record(self.operation_id, "allocation", session=self.session, endpoint=event["endpoint"],
                                    created=event.get("created", False))
            return
        self._log(line)
        if "restoring/creating the " in line:
            self._set_stage("requesting", _note("stage.requesting"))
            return
        if line.startswith(("[allocation] CLI session ", "[allocation] Colab CLI will retry ")):
            self._set_stage("requesting", _note("raw", text=line.removeprefix("[allocation] ")))
            return
        m = re.search(r"\[restore\] box: (.+)", line)
        if m:
            self._set_stage("requesting", _note("box", box=m.group(1)))
            return
        m = re.search(r"\[restore\] ready: session '([^']+)' -> (\S+)", line)
        if m:
            if not self.session:
                self.session = m.group(1)
            if m.group(1) == self.session:
                self._learn_endpoint(m.group(2))
            return
        if "uploading the toolkit" in line:
            self._set_stage("uploading", _note("stage.uploading"))
            return
        if "bootstrapping (runtime" in line:
            self._set_stage("bootstrapping", _note("stage.bootstrapping"))
            return
        if "waiting up to" in line:
            self._set_stage("bootstrapping", _note("waiting"))
            return
        if re.search(r"\] READY$", line):
            self.worker_ready = True
            with self.lock:
                self.state["progress"] = 99.0
                self.last_activity = time.time()
                if self.job_recipe:
                    self.state["live_model"] = self.job_recipe["model"]
                    self.state["selected"] = self.job_recipe["id"]
            self._set_stage("loading", _note("ready.fetching"))
            return
        m = re.search(r"stage:\s+stage=(\w+)", line)
        if m:
            u = re.search(r"\burl=(https?://\S+)", line)
            if u:
                with self.lock:
                    self.state["endpoint"]["base"] = u.group(1).rstrip("/") + "/v1"
            rail = VM_STAGES.get(m.group(1))
            if rail:
                self._set_stage(rail, _note("vm", vm=m.group(1)))
            return
        m = re.search(r"gpu_MiB:\s+([\d.]+),\s*([\d.]+)", line)
        if m:
            with self.lock:
                if self.state["stage"] not in ("stopping", "stopped", "failed"):
                    self.state["note"] = _note("vram", used=m.group(1), total=m.group(2))
            return
        m = re.search(r"(https://[a-z0-9-]+\.trycloudflare\.com)", line)
        if m:
            with self.lock:
                self.state["endpoint"]["base"] = m.group(1) + "/v1"
            return
        if "!!" in line or "BOOTSTRAP_FAILED" in line:
            with self.lock:
                if self.state["stage"] not in ("stopping", "stopped", "failed"):
                    self.state["note"] = _note("raw", text=line)

    # ---- background monitors --------------------------------------------- #

    def _beat(self) -> None:
        while not self._stop_event.wait(2.0):
            with self.lock:
                stage = self.state["stage"]
                if stage in ("ready", "failed", "stopped", "idle", "stopping"):
                    return
                overdue = time.time() - self.job_started > 75 * 60
            if overdue:
                if self._job:
                    self._job.terminate()
                self._fail(_note("fail.timeout"), "Provisioning timeout; applying selected preservation policy")
                return

    def _link_loop(self) -> None:
        mem = {"last_status": 0.0, "keyless": 0}
        while not self._stop_event.wait(LINK_EVERY_S):
            self._link_tick(mem)

    def _telemetry_loop(self) -> None:
        while not self._stop_event.wait(10):
            with self.lock:
                session, endpoint = self.session, self.known_endpoint
                allowed = (bool(self.allocation) and not self.downing and not self.coupling
                           and self.state["stage"] != "failed" and self.settings.transport == "ssh")
            if not allowed or not session or not endpoint:
                continue
            ok, output = self._client.exec_code(session, VM_TELEMETRY, timeout=8)
            try:
                sample = next(json.loads(line[13:]) for line in output.splitlines() if line.startswith("VM_TELEMETRY ")) if ok else None
            except (ValueError, StopIteration):
                sample = None
            with self.lock:
                if endpoint != self.known_endpoint or self._stop_event.is_set():
                    continue
                if sample:
                    self.state.update(machine=sample, machine_at=sample["at"], machine_source="ssh_telemetry", machine_error=None)
                else:
                    self.state["machine_error"] = "Telemetry temporarily unavailable; showing the last sample"

    def _link_tick(self, mem: dict[str, Any]) -> None:
        with self.lock:
            stage = self.state["stage"]
            base = self.state["endpoint"].get("base")
            key = self.state["endpoint"].get("key")
            busy = self.coupling
            epoch = self.epoch
        if stage not in ("ready", "attached") or not base or busy:
            return
        root = root_of(base)
        code, ms = self._runtime_health(root)
        now = time.time()
        with self.lock:
            if self.epoch != epoch or self.state["stage"] != stage:
                return
            link = self.state["link"]
            was_down = link.get("ok") is False
            link["checked_at"] = now
            if code == 200:
                link.update(
                    ok=True,
                    latency_ms=round(ms) if ms else None,
                    fails=0,
                    code=200,
                    ok_at=now,
                    down_since=None,
                )
                if was_down and (self.state.get("note") or {}).get("k") == "link.down":
                    self.state["note"] = _note("ready")
            else:
                link.update(
                    ok=False,
                    fails=int(link.get("fails") or 0) + 1,
                    code=code,
                    down_since=link.get("down_since") or now,
                )
            fails = link["fails"]
            beat_tried = self.state["heartbeat"].get("tried_at") or 0

        if code != 200 and fails == 1 and stage == "ready" and now - beat_tried >= HEARTBEAT_RETRY_S:
            threading.Thread(target=self._keep_alive, kwargs={"heartbeat": True}, daemon=True).start()

        if code == 200:
            if was_down:
                self._log(f"[fe] {root} answers again")
            keyless = mem["keyless"] = mem["keyless"] + 1 if stage == "ready" and not key else 0
            if keyless == 1 or (keyless and keyless % 6 == 0):
                self._log(f"[fe] {root} answers, but control plane holds no key -- asking the VM")
                threading.Thread(target=self.couple, args=("rediscover",), daemon=True).start()
            if now - mem["last_status"] >= STATUS_EVERY_S:
                mem["last_status"] = now
                scode, server, _ = self._http_get(root + "/v1/status", key, 15.0)
                with self.lock:
                    if self.epoch != epoch or self.state["stage"] != stage:
                        return
                    if scode == 200 and isinstance(server, dict):
                        self._absorb_server(server, root)
                    elif scode in (404, 405):
                        self._absorb_server(None, root)
            return

        if stage == "ready" and (
            fails == LINK_FAILS_TO_ASK_VM or (fails > LINK_FAILS_TO_ASK_VM and fails % 3 == 0)
        ):
            with self.lock:
                if self.epoch != epoch or self.state["stage"] != stage:
                    return
                self._log(f"[fe] {root} stopped answering ({fails} checks) -- asking the VM where it is")
                self._fail(_note("link.down", stage="?"), "Gateway health check failed; reconcile runtime and transport",
                           during_start=False)
            threading.Thread(target=self.couple, args=("rediscover",), daemon=True).start()

    def _cancel_renewal(self):
        self.renewal = None
        self.renew_path.unlink(missing_ok=True)

    def _save_renewal(self):
        tmp = self.renew_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.renewal))
        os.replace(tmp, self.renew_path)

    def _queue_renewal(self):
        allocation = self.allocation or {}
        settings = allocation.get("requested_settings")
        runtime = self.state.get("runtime_configuration") or {}
        if settings is None and runtime.get("ENGINE") == "basalt-qwen4":
            settings = {field: int(runtime[key]) for field, key in (
                ("context", "BASALT_CONTEXT"), ("spec", "BASALT_SPEC"),
                ("disk_cache_mib", "BASALT_DISK_CACHE_MIB"), ("max_running", "BASALT_MAX_RUNNING"))
                if str(runtime.get(key, "")).isdecimal()}
        recipe_id = allocation.get("recipe") or self.state.get("selected")
        if not recipe_id:
            return
        self.renewal = {"recipe": recipe_id, "settings": settings or {},
                        "lost": allocation["endpoint"], "attempt": 0, "retry_at": time.time(), "phase": "lost"}
        self._save_renewal()

    def _recover(self):
        with self.lock:
            plan = self.renewal
            if (not plan or self.renew_busy or not self.settings.continuous or self.external
                    or self._job or self.downing or self.coupling or self.active_requests
                    or self.state["stage"] not in ("stopped", "failed", "idle")
                    or time.time() < plan["retry_at"] or self._stop_event.is_set()):
                return
            self.renew_busy = True
            plan["attempt"] += 1
            plan.update(phase="checking", retry_at=time.time()+min(300, 15*2**min(5,plan["attempt"]-1)))
            self._save_renewal()
        code = "retry"
        try:
            if not self.colab.ready():
                code = "colab_setup"
                return
            sessions = self._probe_sessions()
            if sessions is None or any(row.get("endpoint") == plan["lost"] for row in sessions):
                code = "checking"
                return
            if self.allocation:
                # Continue only the same replacement VM, never spend twice on a bootstrap error.
                if not any(row.get("ours") for row in sessions):
                    self.couple("probe")
                    return
                if self.couple("probe").get("code") == "coupled":
                    return
            elif sessions or self.ledger.has_open:
                code = "reconcile"
                return
            if not self.allocation:
                self._probe_balance()
                balance = self.state.get("balance") or {}
                if balance.get("cu") is None or time.time() - (balance.get("checked_at") or 0) > 180:
                    code = "budget_balance_pending"
                    return
                if balance.get("assignments"):
                    code = "reconcile"
                    return
            outcome = self.select(plan["recipe"], True, plan["settings"], _renew=plan)
            code = outcome["code"]
        except Exception as exc:
            self._log(f"[Gwen] renewal delayed ({type(exc).__name__})")
        finally:
            with self.lock:
                self.renew_busy = False
                if self.renewal is plan:
                    plan["phase"] = code
                    self._save_renewal()

    def _watch(self) -> None:
        last_probe = time.time()
        last_balance = time.time()
        last_hold = 0.0
        while not self._stop_event.wait(5.0):
            self._refresh_money()
            now = time.time()
            if now - last_balance > BALANCE_EVERY_S:
                last_balance = now
                if self.colab.ready():
                    self._balance_soon()
            with self.lock:
                stage = self.state["stage"]
                op = self.ledger.open_entry
                idle = self._idle_now(now) if stage in ("ready", "failed", "runtime_stopped") and op else None
                self.state["idle_left_s"] = (
                    None if idle is None else int(max(0, self.idle_stop_min * 60 - idle))
                )
                holding = stage in ("requesting", "uploading", "bootstrapping", "loading", "ready", "runtime_stopped", "runtime_stopping") and bool(op) and self._in_use(now)
                self.state["keepalive"]["holding"] = holding
                hold_every = (
                    KEEPALIVE_EVERY_S if self.state["keepalive"].get("at") else KEEPALIVE_FIRST_S
                )
                beat_due = self._beat_due(now, holding)
                in_charge_h = (now - self.charge_started) / 3600.0 if self.charge_started else 0.0
                busy = self.coupling
            if self.renewal and not self.renew_busy and now >= self.renewal["retry_at"] and stage in ("idle", "stopped", "failed"):
                threading.Thread(target=self._recover, daemon=True).start()
                continue
            if op:
                self.ledger.touch_seen(60.0)
            if stage in ("requesting", "uploading", "bootstrapping", "loading", "ready", "failed", "runtime_stopped", "runtime_stopping") and op:
                with self.lock:
                    cu_left = self._cu_totals()["cu_left"]
                    if not self.settings.continuous and cu_left is not None and cu_left <= 0:
                        self._log("[fe] configured compute-unit budget exhausted -- releasing the allocation")
                        self.stop("budget", expected_endpoint=self.known_endpoint)
                        continue
                if idle is not None and idle > self.idle_stop_min * 60:
                    with self.lock:
                        fresh = self._idle_now(time.time())
                        if fresh is not None and fresh > self.idle_stop_min * 60 and self.state["stage"] == stage:
                            self._log(f"[fe] idle for {int(fresh / 60)} min -- stopping the VM")
                            self.stop("idle", expected_endpoint=self.known_endpoint)
                elif not self.settings.continuous and in_charge_h > self.max_session_h:
                    with self.lock:
                        if self.charge_started and time.time() - self.charge_started > self.max_session_h * 3600:
                            self._log(f"[fe] in charge for {in_charge_h:.1f} h -- stopping the VM")
                            self.stop("max_hours", expected_endpoint=self.known_endpoint)
                elif stage == "failed" and not busy and self.allocation and self.colab.ready() and now - last_probe > 45:
                    # The controller may have missed READY while the VM continued
                    # to load. Reconcile only. Never submit another allocation.
                    last_probe = now
                    threading.Thread(target=self.couple, args=("probe",), daemon=True).start()
                elif holding and (now - last_hold >= hold_every or beat_due):
                    last_hold = now
                    threading.Thread(
                        target=self._keep_alive, kwargs={"heartbeat": beat_due}, daemon=True
                    ).start()
            elif (
                stage in ("idle", "stopped", "failed")
                and not busy
                and now - last_probe > SESSIONS_EVERY_S
                and self.colab.ready()
            ):
                last_probe = now
                threading.Thread(target=self.couple, args=("probe",), daemon=True).start()

    def _beat_due(self, now: float, holding: bool) -> bool:
        hb = self.state["heartbeat"]
        return (
            holding
            and now - (hb.get("tried_at") or 0) >= HEARTBEAT_RETRY_S
            and (hb.get("ok") is not True or now - (hb.get("at") or 0) >= HEARTBEAT_EVERY_S)
        )

    def _keep_alive(self, ping: bool = True, heartbeat: bool = False) -> None:
        beat = heartbeat and ping
        with self.lock:
            if self.keepalive_busy:
                return
            self.keepalive_busy = True
            endpoint = self.known_endpoint
            stage = self.state["stage"]
            if beat:
                self.state["heartbeat"]["tried_at"] = time.time()
        try:
            res = self._client.keepalive(self.session, endpoint, ping=ping, heartbeat=beat)
            now = time.time()
            with self.lock:
                current = self.state["stage"] == stage
                hold = self.state["keepalive"]
                before = (hold.get("ok"), hold.get("err"))
                hb = self.state["heartbeat"]
                beat_before = hb.get("err")
                if res.kind == "ok":
                    if ping and current:
                        hold.update(ok=True, err=None, at=now)
                    if beat and current:
                        if res.heartbeat is not None:
                            hb.update(at=now, ok=True, err=None, data=res.heartbeat)
                            data = res.heartbeat
                            gpu = data.get("gpu") or {}
                            machine = {
                                "gpu": dict(gpu, used_mib=gpu.get("mem_used_mib"), total_mib=gpu.get("mem_total_mib")),
                                "ram": data.get("ram"), "disk": data.get("disk"),
                                "uptime_s": data.get("uptime_s"),
                            }
                            self.state.update(machine=machine, machine_at=now, machine_source="colab_kernel")
                        else:
                            hb.update(ok=False, err=res.heartbeat_error or "no answer")
                elif current:
                    hold.update(ok=False, err="gone" if res.kind == "gone" else (res.error or "error")[:160])
                after = (hold.get("ok"), hold.get("err"))

            if res.kind == "ok" and res.endpoint:
                self._learn_endpoint(res.endpoint)
            if res.kind == "ok" and res.reattached:
                self._log(f"[fe] CLI had dropped record of {self.session}; reattached ({res.endpoint})")
            if res.kind == "gone":
                self._log(f"[fe] Colab lists no assignment for {self.session} -- VM is gone")
                if ping and stage == "ready" and current:
                    threading.Thread(target=self.couple, args=("rediscover",), daemon=True).start()
            elif res.kind == "error" and after != before:
                self._log(f"!! keep-alive failed: {(res.error or 'unknown')[:160]}")
            elif res.kind == "ok" and ping and current and before[0] is not True:
                self._log(f"[fe] keep-alive: Colab holds {self.session} while in use")
            if beat and res.kind == "ok" and current:
                self._keep_beat(now, res.heartbeat, res.heartbeat_error)
                if res.heartbeat_error != beat_before:
                    self._log(
                        f"!! heartbeat failed: {res.heartbeat_error} -- Colab may reclaim the box"
                        if res.heartbeat_error
                        else "[fe] heartbeat answers again"
                    )
        finally:
            with self.lock:
                self.keepalive_busy = False

    def _keep_beat(self, now: float, data: dict[str, Any] | None, err: str | None) -> None:
        path = self.state_dir / "heartbeat.jsonl"
        row: dict[str, Any] = {
            "recv": round(now, 1),
            "session": self.session,
            "endpoint": self.known_endpoint,
            "ok": data is not None,
        }
        row.update(data if data is not None else {"error": err})
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.stat().st_size > HEARTBEAT_LOG_MAX:
                os.replace(path, path.with_suffix(".jsonl.1"))
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, separators=(",", ":")) + "\n")
        except OSError as exc:
            self._log(f"!! could not keep heartbeat: {exc!r}")

    def _probe_balance(self) -> None:
        if not self.colab.ready():
            return
        try:
            bal = self._client.fetch_balance()
        except Exception as exc:
            self._log(f"!! balance probe failed: {exc!r}")
            return
        with self.lock:
            self.state["balance"] = bal
            active = self.job_recipe or next((r for r in self.recipes if r["id"] == self.state.get("selected")), None)
            if active and self.allocation and bal.get("assignments") == 1 and bal.get("rate") is not None:
                rate = float(bal["rate"])
                if rate > 0:
                    self.ledger.observe_rate(rate)
                    observed = {"at": bal.get("checked_at", time.time()), "cu_per_hour": rate,
                                "source": "colab_account_single_assignment", "gpu": active["gpu"]}
                    path = self.state_dir / "observed-rates.json"
                    learned = json.loads(path.read_text()) if path.exists() else {}
                    learned[active["gpu"]] = observed
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(learned), encoding="utf-8")
                    os.replace(tmp, path)
                    for row in self.recipes:
                        if row["gpu"] == active["gpu"]:
                            row["cu_per_hour"] = rate
                            row["rate_observation"] = observed

    def _balance_soon(self) -> None:
        threading.Thread(target=self._probe_balance, daemon=True).start()

    def _probe_sessions(self) -> list[dict[str, Any]] | None:
        sessions, raw, sign_in = self._client.list_sessions()
        if sign_in and self.colab.ready():
            self._log("!! Colab asked for a sign-in: saved token no longer works")
            self.colab.check()
        if sessions is None:
            with self.lock:
                self.state["billing"].update(raw=raw, checked_at=time.time(), ok=False)
                first = not self.sessions_failed
                self.sessions_failed = True
            if first:
                tail = (raw.strip().splitlines() or ["?"])[-1][:160]
                self._log(f"!! `colab sessions` did not answer: {tail}")
            return None

        now = time.time()
        named_ep: str | None = None
        with self.lock:
            self.sessions_failed = False
            for s in sessions:
                named = bool(self.session) and s.get("name") == self.session
                bound = (self.allocation or {}).get("endpoint") or self.known_endpoint
                s["ours"] = s.get("endpoint") == bound if bound else named
                if named and s.get("endpoint") and s["ours"]:
                    named_ep = str(s["endpoint"])
            if any(s["ours"] for s in sessions):
                self.absent_since = None
            elif self.absent_since is None:
                self.absent_since = now
            elif now - self.absent_since >= GONE_AFTER_S:
                self.known_endpoint = None
            self.state["billing"] = {
                "count": len(sessions),
                "sessions": sessions,
                "raw": raw,
                "checked_at": now,
                "ok": True,
            }
            changed = self.last_session_count != len(sessions)
            self.last_session_count = len(sessions)

        if named_ep:
            self._learn_endpoint(named_ep)
        if changed and sessions:
            desc = ", ".join(f"{s.get('name')} ({s.get('hardware')})" for s in sessions)
            self._log(f"[fe] server says {len(sessions)} assignment(s) are billing: {desc}")
        return sessions

    def _probe_cli(self) -> None:
        discover = getattr(self._client, "supported_gpus", None)
        if discover is not None:
            accelerators = discover()
            with self.lock:
                self.state["accelerators"] = accelerators
        snap = self.colab.probe()
        self._sync_cli(snap)
        if snap["stage"] != "connected":
            self._log(f"[colab] {snap['stage']} -- open Colab Account panel to connect")
            return
        self._after_connect()

    def _after_connect(self) -> None:
        self._sync_cli(self.colab.snapshot())
        self._balance_soon()
        if self.external:
            self._probe_sessions()
            return
        self.couple("startup")

    def _sync_cli(self, snap: dict[str, Any]) -> None:
        st = snap.get("stage")
        with self.lock:
            self.state["cli"].update(
                colab=(
                    "ok"
                    if st == "connected"
                    else "missing"
                    if st in ("missing", "installing", "install_failed", "no_python")
                    else "unknown"
                    if st == "checking"
                    else "signed_out"
                ),
                where=snap.get("where"),
                checked_at=time.time(),
            )
