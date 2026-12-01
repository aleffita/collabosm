"""Control Plane orchestrator: confirmation gate, provisioning lifecycle, coupling, and safety guards."""

from __future__ import annotations

import collections
import contextlib
import ctypes
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from collabosm import recipes as registry
from collabosm.colab.auth import ColabAuth
from collabosm.colab.client import ColabClient, KeepaliveResult
from collabosm.colab.compat import hf_token_present
from collabosm.config import ServerSettings
from collabosm.ledger import LedgerStore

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
BALANCE_EVERY_S = 300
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
            with contextlib.suppress(Exception):
                self._proc.terminate()


class SubprocessProvisionLauncher:
    """Spawns `python -m collabosm.colab.provisioner up` inside the active uv environment."""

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
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        proc = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            **NO_WINDOW,
        )
        return _SubprocessJobHandle(proc), " ".join(argv)


def _note(key: str, **args: Any) -> dict[str, Any]:
    return {"k": key, "a": args}


def _sanitize(text: str) -> str:
    return text.replace("\x00", "").replace("\r", "")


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
        self.session = self.settings.session
        self.budget_cu = float(self.settings.budget_cu)
        self.idle_stop_min = int(self.settings.idle_stop_min)
        self.max_session_h = float(self.settings.max_session_h)
        self.external = (
            self.settings.external_endpoint.rstrip("/") if self.settings.external_endpoint else None
        )

        self._reg = registry.load(self.settings.recipes_file)
        self.recipes, self.gpus, self.models = registry.catalog_views(self._reg)
        self._http_get = http_get
        self._hf_present = hf_checker
        self._client: ColabBackendProtocol = colab_client or ColabClient()
        self._launcher: ProvisionLauncherProtocol = launcher or SubprocessProvisionLauncher()

        self.lock = threading.RLock()
        self._stop_event = threading.Event()
        self._job: ProvisionJobHandle | None = None
        self.job_recipe: dict[str, Any] | None = None
        self.job_started = 0.0
        self.stage_started = 0.0
        self.last_activity = time.time()
        self.stop_wanted = False
        self.log: collections.deque[str] = collections.deque(maxlen=250)
        self.local_key = self._load_or_create_local_key()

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
        self.known_endpoint: str | None = None
        self.keepalive_busy = False
        self.sessions_failed = False
        self.absent_since: float | None = None
        self.downing = False
        self.epoch = 0

        open_ep = (self.ledger.open_entry or {}).get("endpoint")
        if open_ep and ENDPOINT_ID.match(str(open_ep)):
            self.known_endpoint = str(open_ep)

        self.state: dict[str, Any] = {
            "stage": "idle",
            "progress": 0.0,
            "note": _note("idle.pick"),
            "foot": _note("foot.control"),
            "selected": None,
            "live_model": None,
            "metrics": None,
            "recipes": self.recipes,
            "gpus": self.gpus,
            "models": self.models,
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

    def shutdown(self) -> None:
        self._stop_event.set()

    # ---- money & keys ---------------------------------------------------- #

    def _load_or_create_local_key(self) -> str:
        path = self.state_dir / "local-key"
        try:
            key = path.read_text(encoding="utf-8").strip()
            if key:
                return key
        except OSError:
            pass
        key = "sk-local-" + secrets.token_hex(12)
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(key + "\n", encoding="utf-8")
        except OSError:
            pass
        return key

    def _refresh_money(self) -> None:
        summary = self.ledger.summary()
        with self.lock:
            self.state.update(summary)

    # ---- public API contract --------------------------------------------- #

    def _idle_now(self, now: float) -> float | None:
        policy = self.state.get("idle_policy")
        if policy == "off":
            return None
        last = self.last_activity
        if policy == "server":
            last = max(last, self.server_last_request)
        return now - last

    def _in_use(self, now: float) -> bool:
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
            st["ledger_open"] = op is not None
            st["coupling"] = self.coupling
            st["downing"] = self.downing
            bal = self.state.get("balance") or {}
            rate = (
                bal.get("rate")
                if bal.get("rate") and bal.get("assignments") == 1
                else (op or {}).get("cu_per_hour")
            )
            st["session_cu"] = round(self.state["session_hours"] * rate, 2) if op and rate else None
        st["endpoint"]["key"] = bool(st["endpoint"].get("key"))
        st["local_key"] = self.local_key
        st["tunnel"] = tunnel_view(st)
        st["log_tail"] = list(self.log)[-200:]
        st["colab"] = self.colab.snapshot()
        st["hf"] = self._hf_present()
        st["ledger"] = self.ledger.recent_entries(12)
        return st

    def select(
        self,
        recipe_id: str | None,
        confirm: bool = False,
        overrides: dict[str, Any] | None = None,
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
        recipe["overrides"] = env_overrides

        colab = self.colab.settled(15)
        with self.lock:
            stage = self.state["stage"]
            if stage == "attached":
                return {"ok": False, "code": "attached", "base": self.external}
            if (
                stage in ("requesting", "uploading", "bootstrapping", "loading", "stopping")
                or self.coupling
                or self.downing
            ):
                return {"ok": False, "code": "busy", "stage": "stopping" if self.downing else stage}
            if stage == "ready":
                if self.state["live_model"] == recipe["model"] or self.state.get("adopted"):
                    return {"ok": True, "code": "already"}
                return {"ok": False, "code": "stop_first"}
            if self.ledger.has_open and self.ledger.stale:
                return {"ok": False, "code": "stale_ledger"}
            if not recipe["runnable"]:
                return {"ok": False, "code": "placeholder", "recipe": recipe["id"]}
            if recipe.get("gate") == "hf" and not self._hf_present():
                return {"ok": False, "code": "hf_token", "recipe": recipe["id"]}
            if colab["stage"] != "connected":
                return {"ok": False, "code": "colab_setup", "stage": colab["stage"]}

            bal = self.state.get("balance") or {}
            left = bal["cu"] if bal.get("cu") is not None else self.state["cu_left"]
            need = round(recipe["cu_per_hour"] * ((recipe["eta_min"] + 5) / 60.0), 2)
            if left < max(3.0, need):
                return {"ok": False, "code": "budget", "cu_left": round(left, 1), "cu_need": round(need, 1)}

            eff_ctx = (
                recipe["env"].get("STRATA_CONTEXT")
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
                "usd_per_hour": round(recipe["cu_per_hour"] * 0.0999, 2),
                "eta_min": recipe["eta_min"],
                "cu_estimate": need,
                "budget_cu": self.budget_cu,
                "cu_left": round(left, 2),
                "cu_left_after": round(left - need, 2),
                "balance_real": bal.get("cu") is not None,
                "idle_stop_min": self.idle_stop_min,
                "max_session_h": self.max_session_h,
            }
            if not confirm:
                self.state["confirm"] = warn
                return {"ok": True, "code": "confirm_required", "warning": warn}
            self.state.update(stage="requesting", confirm=None)

        self._start_job(recipe)
        return {"ok": True, "code": "started", "recipe": recipe["id"]}

    def cancel(self) -> dict[str, Any]:
        with self.lock:
            self.state["confirm"] = None
        return {"ok": True, "code": "cancelled"}

    def stop(self, reason: str = "manual") -> dict[str, Any]:
        with self.lock:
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

        cu = self.ledger.close_session(reason)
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

    # ---- HTTP layer helpers ---------------------------------------------- #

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

    def note_metrics(self, metrics: dict[str, Any]) -> None:
        with self.lock:
            self.state["metrics"] = dict(metrics, via="app")

    def touch(self) -> None:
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
            self.epoch += 1
            self.job_recipe = recipe
            self.job_started = time.time()
            self.stage_started = time.time()
            self.stop_wanted = False
            self.started_here = True
            self.charge_started = time.time()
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
        self.ledger.open_session(recipe["id"], recipe["cu_per_hour"])
        self._balance_soon()
        threading.Thread(target=self._beat, daemon=True).start()
        threading.Thread(target=self._run_job, args=(recipe,), daemon=True).start()

    def _run_job(self, recipe: dict[str, Any]) -> None:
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
        if rc == 0 and self.state["stage"] == "ready":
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
            self._log(f"!! READY, but the control plane could not couple ({r.get('code')}) -- chat will 503")

    def _run_down(self) -> None:
        ep = self.known_endpoint if self.known_endpoint and ENDPOINT_ID.match(self.known_endpoint) else None
        lines: list[str] = []
        self._client.stop_session(self.session, ep, on_line=lines.append)
        for line in lines[-8:]:
            self._log(line)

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

    def _do_stop(self, reason: str, cu: float) -> None:
        self._run_down()
        with self.lock:
            self._let_go()
            self.state.update(
                stage="stopped",
                progress=0.0,
                note=_note("stopped", reason=reason, cu=round(cu, 2)),
                foot=_note("foot.stopped", reason=reason),
            )
        self._refresh_money()
        self._probe_sessions()
        self._balance_soon()

    def _fail(self, note: dict[str, Any], why: str, vm_possible: bool = True) -> None:
        cu = self.ledger.close_session("failed")
        note["a"]["autostop"] = "running" if vm_possible else "none"
        with self.lock:
            self._let_go()
            self.state.update(
                stage="failed",
                note=note,
                metrics=None,
                foot=_note("foot.failed", cu=round(cu, 2)),
            )
        self._log("!! " + why)
        self._refresh_money()
        if not vm_possible:
            return
        self._run_down_marked()
        with self.lock:
            if self.state["stage"] == "failed":
                self.state["note"]["a"]["autostop"] = "done"
        self._probe_sessions()

    def _vm_gone(self, token: int | None = None) -> None:
        with self.lock:
            if token is not None and token != self.epoch:
                return
        cu = self.ledger.close_session("vm_gone")
        with self.lock:
            self._let_go()
            self.state.update(
                stage="stopped",
                progress=0.0,
                note=_note("vm.gone", cu=round(cu, 2)),
                foot=_note("foot.stopped", reason="vm_gone"),
            )
        self._log(f"[fe] our session is gone -- billing closed at {cu:.2f} CU")
        self._refresh_money()
        threading.Thread(target=self._run_down_marked, daemon=True).start()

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
                found.update(url=ep.get("url"), key=ep.get("key"), stage="ready", recipe=ep.get("recipe"))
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
        named = (server or {}).get("recipe") or hint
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
            if not self.charge_started:
                self.charge_started = time.time()
        return recipe

    def _learn_endpoint(self, ep: str | None) -> None:
        if not ep or not ENDPOINT_ID.match(ep):
            return
        with self.lock:
            self.known_endpoint = ep
        self.ledger.set_endpoint(ep)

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
        if ours.get("name") != self.session:
            self._keep_alive(ping=False)
        found = self._discover()
        url, key = (found.get("url") or "").rstrip("/"), found.get("key")
        code, ms = 0, None
        if url and key:
            code, _, ms = self._http_get(url + "/health", None, 10.0)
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
        local = _local_machine(self.state_dir) if not machine and root and _is_loopback(root) else None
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
            self.log.append(line.rstrip())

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
            floor = STAGE_SPAN.get(stage, (100.0, 100.0))[0]
            self.state["stage"] = stage
            self.state["progress"] = max(self.state["progress"], floor)
            if note:
                self.state["note"] = note

    def _absorb(self, raw: str) -> None:
        line = raw.strip()
        if not line:
            return
        self._log(line)
        if "restoring/creating the " in line:
            self._set_stage("requesting", _note("stage.requesting"))
            return
        m = re.search(r"\[restore\] box: (.+)", line)
        if m:
            self._set_stage("requesting", _note("box", box=m.group(1)))
            return
        m = re.search(r"\[restore\] ready: session '([^']+)' -> (\S+)", line)
        if m:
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
            with self.lock:
                self.state["progress"] = 99.0
                self.last_activity = time.time()
                if self.job_recipe:
                    self.state["live_model"] = self.job_recipe["model"]
                    self.state["selected"] = self.job_recipe["id"]
            self._set_stage("ready", _note("ready.fetching"))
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
                floor, ceil = STAGE_SPAN.get(stage, (0.0, 0.0))
                elapsed = time.time() - self.stage_started
                grown = floor + (ceil - floor) * min(1.0, elapsed / STAGE_SECS.get(stage, 120.0))
                self.state["progress"] = round(max(self.state["progress"], grown), 1)
                overdue = time.time() - self.job_started > 75 * 60
            if overdue:
                self._log("[fe] job ran past 75 min -- stopping")
                self.stop("job_timeout")
                return

    def _link_loop(self) -> None:
        mem = {"last_status": 0.0, "keyless": 0}
        while not self._stop_event.wait(LINK_EVERY_S):
            self._link_tick(mem)

    def _link_tick(self, mem: dict[str, Any]) -> None:
        with self.lock:
            stage = self.state["stage"]
            base = self.state["endpoint"].get("base")
            key = self.state["endpoint"].get("key")
            busy = self.coupling
        if stage not in ("ready", "attached") or not base or busy:
            return
        root = root_of(base)
        code, _, ms = self._http_get(root + "/health", None, 10.0)
        now = time.time()
        with self.lock:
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
                if scode == 200 and isinstance(server, dict):
                    self._absorb_server(server, root)
                elif scode in (404, 405):
                    self._absorb_server(None, root)
            return

        if stage == "ready" and (
            fails == LINK_FAILS_TO_ASK_VM or (fails > LINK_FAILS_TO_ASK_VM and fails % 3 == 0)
        ):
            with self.lock:
                self.state["note"] = _note("link.down", stage="?")
            self._log(f"[fe] {root} stopped answering ({fails} checks) -- asking the VM where it is")
            threading.Thread(target=self.couple, args=("rediscover",), daemon=True).start()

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
                idle = self._idle_now(now) if stage == "ready" and op else None
                self.state["idle_left_s"] = (
                    None if idle is None else int(max(0, self.idle_stop_min * 60 - idle))
                )
                holding = stage == "ready" and bool(op) and self._in_use(now)
                self.state["keepalive"]["holding"] = holding
                hold_every = (
                    KEEPALIVE_EVERY_S if self.state["keepalive"].get("at") else KEEPALIVE_FIRST_S
                )
                beat_due = self._beat_due(now, holding)
                in_charge_h = (now - self.charge_started) / 3600.0 if self.charge_started else 0.0
                busy = self.coupling
            if op:
                self.ledger.touch_seen(60.0)
            if stage == "ready" and op:
                if idle is not None and idle > self.idle_stop_min * 60:
                    self._log(f"[fe] idle for {int(idle / 60)} min -- stopping the VM")
                    self.stop("idle")
                elif in_charge_h > self.max_session_h:
                    self._log(f"[fe] in charge for {in_charge_h:.1f} h -- stopping the VM")
                    self.stop("max_hours")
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
                named = s.get("name") == self.session
                s["ours"] = named or (
                    s.get("name") in (None, "?")
                    and bool(s.get("endpoint"))
                    and s.get("endpoint") == self.known_endpoint
                )
                if named and s.get("endpoint"):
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
