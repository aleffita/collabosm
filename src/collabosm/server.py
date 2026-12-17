"""FastAPI Control Plane & async OpenAI-compatible SSE gateway (zero globals, zero mock flags)."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import secrets
import threading
import time
import urllib.parse
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, StrictBool

from collabosm.chat_state import Storage, install_state, manifest, profile_cookie
from collabosm.commands import VMCommands
from collabosm.config import ASSETS_DIR, ICONS_DIR, SHELL_HTML, UPSTREAM_DIR, ServerSettings
from collabosm.control import ControlPlane
from collabosm.gwen_identity import Notebook, apply_identity
from collabosm.gwen_mcp import research_mcp
from collabosm.live_chat import BUNDLE, attribute_messages, install_chat, webui_bundle
from collabosm.mcp_server import ControlClient, create_mcp

LOOPBACK_NAMES = ("127.0.0.1", "localhost", "::1", "testserver")
SSE_PREFILL_KEEPALIVE_S = 15
QWEN4_ALIAS = "Qwen4"
GWEN = "Gwen"
# MultiModalConfig.get_limit_per_prompt in the pinned vLLM build.
VLLM_DEFAULT_MM_LIMIT = 999
QWEN4_VLLM_REASONING_EFFORTS = {"off": "none", "low": "low", "high": "high", "xhigh": "xhigh"}
QWEN4_BASALT_REASONING_EFFORTS = {"off": "off", "low": "low", "high": "high", "xhigh": "xhigh"}
DEFAULT_REASONING_EFFORTS = QWEN4_BASALT_REASONING_EFFORTS
NO_LIVE_SESSION_MSG = (
    "No GPU instance is running: select a recipe in the Control Plane tab and wait for Ready before sending."
)
SELECT_STATUS_CODES = {
    "allocation_changed": 409,
    "allocation_hardware_mismatch": 409,
    "accelerator_unsupported": 422,
    "unknown_recipe": 404,
    "busy": 409,
    "budget": 409,
    "budget_balance_pending": 409,
    "placeholder": 409,
    "stop_first": 409,
    "stale_ledger": 409,
    "colab_setup": 409,
    "colab_native": 409,
    "attached": 409,
    "hf_token": 409,
    "error": 400,
}


class SelectRequest(BaseModel):
    recipe: str | None = None
    confirm: bool = False
    overrides: dict[str, Any] | None = None
    replace_endpoint: str | None = None
    force_restart: StrictBool = False


class PublicKeyRequest(BaseModel):
    label: str | None = None
    revoke: str | None = None


class PublicationRequest(BaseModel):
    action: str = "start"


class RuntimeRequest(BaseModel):
    force_restart: StrictBool = False
    model: str
    gpu: str = "l4"
    confirm: bool = False
    overrides: dict[str, Any] | None = None


class CommandRequest(BaseModel):
    command: str
    cwd: str = "/content"
    timeout_s: int = 300


class StopRequest(BaseModel):
    expected_endpoint: str | None = None


class Meter:
    """Measure TTFT and server-reported prefill/decode timings across Chat & Responses streams."""

    FIRST = (
        "response.output_text.delta",
        "response.reasoning_text.delta",
        "response.custom_tool_call_input.delta",
        "response.function_call_arguments.delta",
    )

    def __init__(self) -> None:
        self.t0 = time.time()
        self.ttft: float | None = None
        self.last_delta_at: float | None = None
        self.timings: dict[str, Any] | None = None
        self.usage: dict[str, Any] | None = None

    def feed(self, line: bytes) -> None:
        if not line.startswith(b"data: {"):
            return
        try:
            ev = json.loads(line[6:])
        except ValueError:
            return
        self._take(ev)
        d = ((ev.get("choices") or [{}])[0] or {}).get("delta") or {}
        if d.get("content") or d.get("reasoning_content") or (ev.get("type") in self.FIRST and ev.get("delta")):
            self.last_delta_at = time.time()
            if self.ttft is None:
                self.ttft = time.time() - self.t0

    def whole(self, data: bytes) -> None:
        with contextlib.suppress(ValueError):
            self._take(json.loads(data))

    def _take(self, ev: Any) -> None:
        if isinstance(ev, dict):
            self.timings = ev.get("timings") or self.timings
            self.usage = ev.get("usage") or self.usage
            if isinstance(ev.get("response"), dict):
                self.usage = ev["response"].get("usage") or self.usage

    def result(self) -> dict[str, Any] | None:
        if self.ttft is None and not self.timings:
            return None
        t, u = self.timings or {}, self.usage or {}
        total = u.get("prompt_tokens", u.get("input_tokens"))
        cached = (u.get("prompt_tokens_details") or u.get("input_tokens_details") or {}).get(
            "cached_tokens"
        )
        new = (total - (cached or 0)) if isinstance(total, int) else None
        completion = t.get("predicted_n", u.get("completion_tokens", u.get("output_tokens")))
        observed_decode = None
        if completion and completion > 1 and self.ttft is not None and self.last_delta_at:
            interval = self.last_delta_at - (self.t0 + self.ttft)
            if interval > 0:
                observed_decode = (completion - 1) / interval

        def rate(n: Any, ms: Any, given: Any) -> float | None:
            if given:
                return float(given)
            return round(n / ms * 1000.0, 1) if n and ms else None

        return {
            "at": int(time.time()),
            "source": "server" if t else "proxy",
            "ttft_s": round(self.ttft, 3) if self.ttft is not None else None,
            "total_s": round(time.time() - self.t0, 2),
            "prefill": rate(t.get("prompt_n"), t.get("prompt_ms"), t.get("prompt_per_second")),
            "decode": rate(t.get("predicted_n"), t.get("predicted_ms"), t.get("predicted_per_second")) if t else observed_decode,
            "decode_source": "server" if t else "client_observed",
            "prompt_n": t.get("prompt_n", new),
            "prompt_total": (((t.get("prompt_n") or 0) + (t.get("cache_n") or 0)) if t else total),
            "cache_n": t.get("cache_n", cached),
            "predicted_n": t.get("predicted_n", u.get("completion_tokens", u.get("output_tokens"))),
        }


def webui_ctx(server: dict[str, Any] | None, default: int) -> int:
    n_ctx = int((server or {}).get("cache_max_tokens") or default)
    window = ((server or {}).get("context") or {}).get("max_positions")
    return min(n_ctx, int(window)) if window else n_ctx


def names_this_server(hostport: str, *, host: str, port: int) -> bool:
    try:
        parts = urllib.parse.urlsplit("//" + hostport)
        h, p = parts.hostname, parts.port
    except ValueError:
        return False
    if h == "testserver" and p is None:
        return True
    return (p or 80) == port and (h in LOOPBACK_NAMES or h == host)


def app_answers(url: str) -> bool:
    """True if a live collabosm instance is already serving at `url`."""
    try:
        r = httpx.get(url.rstrip("/") + "/control/status", timeout=1.5)
        data = r.json()
        return isinstance(data, dict) and "stage" in data and "colab" in data
    except Exception:
        return False


def _is_qwen4(model: Any) -> bool:
    return isinstance(model, str) and (model.casefold().startswith("qwen4") or model.casefold() == "gwen")


def _display_model(model: Any) -> Any:
    return GWEN if _is_qwen4(model) else model


def _public_response(data: bytes) -> bytes:
    """Alias only the envelope. Never rewrite generated text, tool calls or token bytes."""
    if b'"model"' not in data:
        return data
    try:
        obj = json.loads(data)
    except (ValueError, UnicodeError):
        return data
    if isinstance(obj, dict) and _is_qwen4(obj.get("model")):
        obj["model"] = GWEN
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()
    return data


def _public_event(event: bytes) -> bytes:
    if b'"model"' not in event:
        return event
    return b"\n".join(b"data: " + _public_response(line[5:].lstrip()) if line.startswith(b"data:") else line
                       for line in event.split(b"\n"))


def _enrich_models_payload(raw: bytes, control: ControlPlane) -> bytes:
    """Enrich upstream /v1/models JSON with reasoning, tools, context_length, and modalities."""
    try:
        payload = json.loads(raw.decode("utf-8"))
    except Exception:
        return raw
    if not isinstance(payload, dict):
        return raw

    active_rid = control.state.get("selected")
    by_rid = {r["id"]: r for r in control.recipes}
    by_served = {r.get("served_id"): r for r in control.recipes if r.get("served_id")}
    active_r = control.job_recipe or (by_rid.get(active_rid) if active_rid else None)
    active_model = control.state.get("live_model") or (active_r or {}).get("served_id")

    def _enrich_item(item: dict[str, Any]) -> None:
        mid = str(item.get("id") or item.get("model") or item.get("name") or "")
        is_active = not mid or mid == active_model or (mid == QWEN4_ALIAS and _is_qwen4(active_model))
        rec = (active_r if is_active else None) or by_served.get(mid)
        meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
        effective_env = control.state.get("runtime_configuration") if is_active else None
        env = effective_env or (rec or {}).get("env") or {}
        ctx = int(
            env.get("BASALT_CONTEXT")
            or item.get("max_model_len")
            or meta.get("n_ctx")
            or env.get("LLAMA_CONTEXT")
            or env.get("VLLM_CONTEXT")
            or env.get("STRATA_CONTEXT")
            or env.get("CACHE_SIZE")
            or env.get("MAYA_CONTEXT")
            or (rec or {}).get("native_ctx")
            or 0
        )
        arch = item.get("architecture")
        if not isinstance(arch, dict):
            arch = {}
            item["architecture"] = arch
        upstream_modalities = arch.get("input_modalities") or item.get("input") or []
        upstream_caps = item.get("capabilities") or []
        upstream_modalities = upstream_modalities if isinstance(upstream_modalities, list) else []
        upstream_caps = upstream_caps if isinstance(upstream_caps, list) else []
        has_vision = bool((rec or {}).get("vision")) or "image" in upstream_modalities or "vision" in upstream_caps
        has_video = "video" in upstream_modalities or "video" in upstream_caps
        if env.get("ENGINE") == "vllm":
            limits = {}
            with contextlib.suppress(TypeError, ValueError):
                limits = json.loads(env.get("VLLM_LIMIT_MM") or "{}")

            def count(modality: str, fallback: int = 0) -> int:
                limit = limits.get(modality) if isinstance(limits, dict) else None
                if isinstance(limit, dict):
                    limit = limit.get("count")
                if limit is None:
                    return fallback
                return limit if type(limit) is int and limit > 0 else 0

            item["max_images_per_prompt"] = count("image", VLLM_DEFAULT_MM_LIMIT if has_vision else 0)
            has_vision = item["max_images_per_prompt"] > 0
            has_video = count("video") > 0
            if _is_qwen4(mid) or (is_active and _is_qwen4(active_model)):
                item["reasoningEfforts"] = QWEN4_VLLM_REASONING_EFFORTS
        elif env.get("ENGINE") in ("llamacpp", "ik-llama"):
            has_vision = has_vision and env.get("LLAMA_VISION", "none") != "none"
        elif env.get("ENGINE") == "basalt-qwen4" and is_active:
            item["reasoningEfforts"] = QWEN4_BASALT_REASONING_EFFORTS
        elif env.get("ENGINE") in ("strata", "strata-orca"):
            has_vision = has_vision and env.get("STRATA_VISION", "none") in ("cpu", "gpu")
            if is_active or _is_qwen4(mid):
                item["reasoningEfforts"] = DEFAULT_REASONING_EFFORTS
        elif env.get("ENGINE") == "exl3":
            if "VISION" in env:
                has_vision = has_vision and str(env["VISION"]) == "1"
            item.setdefault("supported_reasoning_levels", ["low", "medium", "xhigh"])
            item.setdefault("reasoningEfforts", DEFAULT_REASONING_EFFORTS)

        item["reasoning"] = True
        if ctx > 0:
            item["context_length"] = ctx
            item["context_window"] = ctx
        item["supported_parameters"] = [
            "reasoning_effort",
            "tools",
            "tool_choice",
            "temperature",
            "top_p",
            "max_tokens",
        ]
        caps = [
            cap for cap in upstream_caps
            if isinstance(cap, str) and cap not in ("vision", "video")
        ]
        additions = ["completion", "tools", "reasoning"]
        if has_vision:
            additions.append("vision")
        if has_video:
            additions.append("video")
        for cap in additions:
            if cap not in caps:
                caps.append(cap)
        item["capabilities"] = caps
        mods = ["text"]
        if has_vision:
            mods.append("image")
        if has_video:
            mods.append("video")
        item["input"] = [m for m in mods if m != "video"]
        arch["input_modalities"] = mods
        arch.setdefault("output_modalities", ["text"])

    for key in ("data", "models"):
        seq = payload.get(key)
        if not isinstance(seq, list):
            continue
        entries = [entry for entry in seq if isinstance(entry, dict)]
        for entry in entries:
            _enrich_item(entry)
        for entry in entries:
            if entry.get("id") == QWEN4_ALIAS:
                entry.update(id=GWEN, name=GWEN)
                if entry.get("model") == QWEN4_ALIAS:
                    entry["model"] = GWEN
        if any(entry.get("id") == GWEN for entry in entries):
            continue
        qwen4 = [entry for entry in entries if _is_qwen4(entry.get("id"))]
        primary = next((entry for entry in qwen4 if entry.get("id") == active_model), None)
        if primary is None and active_model is None and len(qwen4) == 1:
            primary = qwen4[0]
        if primary is not None:
            seq.append({**primary, "id": GWEN, "name": GWEN})
    return json.dumps(payload).encode("utf-8")


async def _sse_events(response: httpx.Response) -> AsyncIterator[bytes]:
    """Forward whole events. A stalled multiline event must not be committed by a ping."""
    event = bytearray()
    async for line in response.aiter_lines():
        event.extend(line.encode("utf-8") + b"\n")
        if not line:
            yield bytes(event)
            event.clear()
        if len(event) > 8 * 1024 * 1024:
            raise httpx.RemoteProtocolError("Oversized SSE event")
    if event:
        # The transport closed before the empty line that dispatches this event.
        raise httpx.RemoteProtocolError("Truncated SSE event")


async def _sse_with_heartbeat(response: httpx.Response, meter: Meter | None) -> AsyncIterator[bytes]:
    events = _sse_events(response)
    pending: asyncio.Future[bytes | None] | None = None
    try:
        while True:
            pending = asyncio.ensure_future(anext(events, None))
            while not pending.done():
                done, _ = await asyncio.wait((pending,), timeout=SSE_PREFILL_KEEPALIVE_S)
                if not done:
                    yield b": waiting for inference\n\n"
            event = pending.result()
            pending = None
            if event is None:
                return
            if meter is not None:
                for line in event.splitlines():
                    meter.feed(line)
            yield event
    except httpx.HTTPError:
        # The POST may have generated tokens or tool calls. Never replay it automatically.
        yield (b'event: error\ndata: {"error":{"message":"Upstream stream interrupted",'
               b'"type":"upstream_stream_error"}}\n\n')
    finally:
        if pending is not None and not pending.done():
            pending.cancel()
            with contextlib.suppress(asyncio.CancelledError, httpx.HTTPError):
                await pending


def _inference_client(cfg: ServerSettings) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=httpx.Timeout(cfg.proxy_timeout_s, connect=30.0, pool=30.0),
        limits=httpx.Limits(max_connections=128, max_keepalive_connections=32, keepalive_expiry=30.0),
        trust_env=bool(cfg.external_endpoint),
    )


def create_app(
    control: ControlPlane,
    settings: ServerSettings | None = None,
    *,
    shutdown_fn: Callable[[], None] | None = None,
) -> FastAPI:
    cfg = settings or control.settings
    commands = VMCommands(control)
    notebook = Notebook()
    def appearance(color):
        rooms = list(app.state.chat_rooms.values())
        if color and any(m.color[:5].upper()==color[:5].upper() for t in rooms for m in t.palette()):
            raise ValueError("This color is already taken")
        chosen = notebook.color(color)
        app.state.gwen_color = chosen
        for t in rooms:
            if chosen != t.gwen_color:
                t.gwen_color = chosen
                t.feed.emit("color", {"gwen_color":chosen})
        return chosen

    research = research_mcp(commands, notebook, appearance)
    tools_app = research.streamable_http_app(stateless_http=True)
    tools_app.mount("/legacy", research.sse_app())

    @contextlib.asynccontextmanager
    async def lifespan(instance: FastAPI) -> AsyncIterator[None]:
        async with (_inference_client(cfg) as upstream, tools_app.router.lifespan_context(tools_app),
                    chat_app.router.lifespan_context(chat_app)):
            instance.state.upstream = upstream
            try:
                yield
            finally:
                await instance.state.guest_tunnel.close()
                instance.state.upstream = None

    app = FastAPI(title="Gwen", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.gwen_color = notebook.color()
    app.state.control = control
    app.state.settings = cfg
    # A controller reload must not sign out open tabs. Use a separate
    # purpose-bound session value, never the operator credential itself.
    browser_session = hmac.digest(control.local_key.encode(), b"collabosm/browser/v1", "sha256").hex()
    storage = Storage(control.state_dir)
    chat_key = hmac.digest(control.local_key.encode(), b"collabosm/chat/v1", "sha256").hex()
    research_key = hmac.digest(control.local_key.encode(), b"collabosm/research/v1", "sha256").hex()
    inference_key = hmac.digest(control.local_key.encode(), b"collabosm/inference/v1", "sha256").hex()
    install_state(app, storage)
    install_chat(app, browser_session, control.local_key, storage, chat_key)
    client = ControlClient(f"http://127.0.0.1:{cfg.port}", control.state_dir, httpx.ASGITransport(app=app))
    chat_sdk = create_mcp(client, chat_only=True)
    chat_app = chat_sdk.streamable_http_app(stateless_http=True)
    chat_app.mount("/legacy", chat_sdk.sse_app())
    app.mount("/control/chat", chat_app)
    app.mount("/control/gwen", tools_app)

    class InFlightRequests:
        def __init__(self, app: Any) -> None:
            self.app = app

        async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
            tracked = scope["type"] == "http" and scope.get("method") == "POST" and scope.get("path", "").startswith("/v1/")
            if tracked and scope["path"] in ("/v1/chat/completions", "/v1/responses") and control.recovering():
                scope["gwen_waiting"] = True
                tracked = False
            if tracked:
                control.request_started()
            try:
                await self.app(scope, receive, send)
            finally:
                if tracked or scope.get("gwen_resumed"):
                    control.request_finished()

    app.add_middleware(InFlightRequests)

    # ---- CSRF & DNS-rebinding protection --------------------------------- #

    @app.middleware("http")
    async def same_origin_guard(request: Request, call_next: Any) -> Response:
        host_hdr = request.headers.get("host") or ""
        if not names_this_server(host_hdr, host=cfg.host, port=cfg.port):
            return JSONResponse(
                {"error": {"message": "Host does not name this server", "type": "cross_site_refused"}},
                status_code=403,
            )
        if request.method == "POST":
            ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":
                return JSONResponse(
                    {"error": {"message": "POST bodies must be application/json", "type": "cross_site_refused"}},
                    status_code=415,
                )
            origin = request.headers.get("origin")
            if origin is not None:
                u = urllib.parse.urlsplit(origin)
                if u.scheme != "http" or not names_this_server(u.netloc, host=cfg.host, port=cfg.port):
                    return JSONResponse(
                        {"error": {"message": "cross-origin POST refused", "type": "cross_site_refused"}},
                        status_code=403,
                    )
            site = (request.headers.get("sec-fetch-site") or "").lower()
            if site and site not in ("same-origin", "none"):
                return JSONResponse(
                    {"error": {"message": "cross-site POST refused", "type": "cross_site_refused"}},
                    status_code=403,
                )
        if request.url.path.startswith("/control/chat"):
            supplied = request.headers.get("authorization", "").encode()
            if not secrets.compare_digest(supplied, ("Bearer " + chat_key).encode()):
                return JSONResponse({"error": "unauthorized"}, status_code=401)
        if request.url.path.startswith("/control/identity") and (
            request.headers.get("sec-fetch-site") != "same-origin" or
            not secrets.compare_digest(request.cookies.get("collabosm-session", "").encode(), browser_session.encode())
        ):
            return JSONResponse({"error": "Browser session required"}, status_code=401)
        if request.url.path.startswith("/control/gwen"):
            bearer = request.headers.get("authorization", "").encode()
            cookie = request.cookies.get("collabosm-session", "").encode()
            ui = (request.headers.get("sec-fetch-site") == "same-origin" and
                  secrets.compare_digest(cookie, browser_session.encode()))
            if not ui and not any(secrets.compare_digest(bearer, ("Bearer " + key).encode())
                                  for key in (control.local_key, research_key)):
                return JSONResponse({"error": "unauthorized"}, status_code=401)
        if request.url.path.startswith("/control/commands"):
            token = request.headers.get("authorization", "").removeprefix("Bearer ")
            if not secrets.compare_digest(token, control.local_key):
                return JSONResponse({"ok": False, "code": "unauthorized"}, status_code=401)
        response = await call_next(request)
        if request.url.path.startswith(("/control/live", "/control/gwen/", "/control/chat", "/control/drafts", "/control/identity", "/guest")):
            response.headers["Cache-Control"] = "no-store"
        return response

    # ---- Control Plane API ----------------------------------------------- #

    @app.get("/healthz")
    async def healthz() -> JSONResponse:
        return JSONResponse({"ok": True}, headers={"Cache-Control": "no-store"})

    @app.get("/control/identity")
    def identity_panel():
        return {**notebook.identity(), "proposals": notebook.pending()}

    @app.post("/control/identity/edit")
    def identity_edit(body: dict[str, str]):
        if set(body) != {"revision", "identity"} or not 1 <= len(body["identity"].strip()) <= 12000 or "\x00" in body["identity"]:
            return JSONResponse({"error": "Invalid identity"}, status_code=422)
        try:
            return notebook.edit(body["revision"], body["identity"])
        except ValueError:
            return JSONResponse({"error": "Stale revision"}, status_code=409)

    @app.get("/control/identity/history")
    def identity_history():
        return notebook.revisions()

    @app.get("/control/identity/history/{ident}")
    def identity_version(ident: str):
        try:
            return notebook.archived(ident)
        except ValueError:
            return JSONResponse({"error": "Unknown revision"}, status_code=404)

    @app.post("/control/identity/notes")
    def memory_notes(body: dict[str, str], page: int = 0):
        # Keep private search terms out of URLs, referrers and access logs.
        query = body.get("query", "").strip()
        try:
            return notebook.search(query, 12) if query else notebook.browse(max(0, page))
        except ValueError:
            return JSONResponse({"error": "Invalid query"}, status_code=422)

    @app.get("/control/identity/notes/{ident}")
    def memory_note(ident: str):
        try:
            return notebook.read(ident)
        except ValueError:
            return JSONResponse({"error": "Unknown note"}, status_code=404)

    @app.post("/control/identity/{ident}")
    def identity_decision(ident: UUID, decision: dict[str, StrictBool]):
        if set(decision) != {"approve"}:
            return JSONResponse({"error": "Decision required"}, status_code=422)
        try:
            return notebook.decide(ident, decision["approve"])
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)

    @app.get("/control/status")
    def control_status(request: Request) -> JSONResponse:
        status = control.status()
        status["display_model"] = _display_model(status.get("live_model"))
        status["gwen_color"] = app.state.gwen_color
        status["ui_revision"] = manifest()["ui"]
        response = JSONResponse(status, headers={"Cache-Control": "no-store"})
        if request.headers.get("sec-fetch-site") == "same-origin":
            if request.cookies.get("collabosm-session") != browser_session:
                response.set_cookie("collabosm-session", browser_session, httponly=True, samesite="strict")
            profile_cookie(request, response)
        return response

    @app.post("/control/select")
    def control_select(req: SelectRequest) -> JSONResponse:
        res = control.select(req.recipe, confirm=req.confirm, overrides=req.overrides,
                             replace_endpoint=req.replace_endpoint, **({"force_restart": True} if req.force_restart else {}))
        status = SELECT_STATUS_CODES.get(str(res.get("code")), 200)
        return JSONResponse(res, status_code=status, headers={"Cache-Control": "no-store"})

    @app.post("/control/runtime/apply")
    def apply_runtime(req: RuntimeRequest) -> JSONResponse:
        allocation_recipe = next((r for r in control.recipes if r["id"] == (control.allocation or {}).get("recipe")), None)
        gpu = allocation_recipe["gpu"] if allocation_recipe else req.gpu
        candidate = next((r for r in control.recipes if r["gpu"] == gpu and r["id"].split("/", 1)[-1] == req.model), None)
        if not candidate:
            return JSONResponse({"ok": False, "code": "model_unavailable_on_allocation"}, status_code=422)
        result = control.select(candidate["id"], confirm=req.confirm, overrides=req.overrides,
                                **({"force_restart": True} if req.force_restart else {}))
        return JSONResponse(result, status_code=SELECT_STATUS_CODES.get(str(result.get("code")), 200))

    @app.post("/control/commands")
    def start_command(req: CommandRequest) -> JSONResponse:
        try:
            return JSONResponse(commands.start(req.command, req.cwd, req.timeout_s), status_code=202)
        except (ValueError, RuntimeError) as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=409)

    @app.get("/control/commands/{ident}")
    def inspect_command(ident: str) -> JSONResponse:
        try:
            return JSONResponse(commands.inspect(ident), headers={"Cache-Control": "no-store"})
        except (ValueError, RuntimeError) as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=409)

    @app.post("/control/commands/{ident}/cancel")
    def cancel_command(ident: str) -> JSONResponse:
        try:
            return JSONResponse(commands.inspect(ident, cancel=True))
        except (ValueError, RuntimeError) as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=409)

    @app.post("/control/preferences")
    def control_preferences(values: dict[str, Any]) -> JSONResponse:
        try:
            result = control.preferences(values)
        except ValueError as exc:
            return JSONResponse({"ok": False, "code": "invalid_preferences", "error": str(exc)}, status_code=422)
        return JSONResponse(result, status_code=200 if result["ok"] else 409)

    @app.post("/control/public-keys")
    async def public_keys(req: PublicKeyRequest) -> JSONResponse:
        result = control.public_keys(label=req.label, revoke=req.revoke)
        return JSONResponse(result, status_code=200 if result["ok"] else 409,
                            headers={"Cache-Control": "no-store"})

    @app.post("/control/publication")
    async def publication(req: PublicationRequest) -> JSONResponse:
        result = control.publication(req.action)
        return JSONResponse(result, status_code=202 if result["ok"] else 409)

    @app.post("/control/public-default")
    async def public_default() -> JSONResponse:
        if not control.session:
            return JSONResponse({"ok": False, "code": "not_live"}, status_code=409)
        key = control._client.fetch_file(control.session, "/content/public-default-key.txt")
        if key:
            ok, _ = control._client.exec_code(control.session,
                "import pathlib; pathlib.Path('/content/public-default-key.txt').unlink(missing_ok=True)", timeout=30)
            if ok:
                return JSONResponse({"ok": True, "secret": key}, headers={"Cache-Control": "no-store"})
        return JSONResponse({"ok": False, "code": "already_revealed_or_disabled"}, status_code=409)

    @app.post("/control/cancel")
    async def control_cancel() -> JSONResponse:
        return JSONResponse(control.cancel(), headers={"Cache-Control": "no-store"})

    @app.post("/control/abort")
    async def abort_operation() -> JSONResponse:
        if control._job:
            control._job.terminate()
        control._fail({"k": "operation.cancelled", "a": {}}, "Procedure cancelled; VM preserved", vm_possible=False)
        return JSONResponse({"ok": True, "code": "cancelled_preserved"})

    @app.post("/control/stop")
    async def control_stop(req: StopRequest) -> JSONResponse:
        result = control.stop("manual", expected_endpoint=req.expected_endpoint)
        return JSONResponse(result, status_code=200 if result["ok"] else 409, headers={"Cache-Control": "no-store"})

    @app.post("/control/runtime/stop")
    async def control_runtime_stop() -> JSONResponse:
        result = control.stop_runtime()
        return JSONResponse(result, status_code=202 if result["ok"] else 409,
                            headers={"Cache-Control": "no-store"})

    @app.post("/control/couple")
    def control_couple() -> JSONResponse:
        threading.Thread(target=control.couple, args=("manual",), daemon=True).start()
        return JSONResponse({"ok": True, "code": "coupling"}, headers={"Cache-Control": "no-store"})

    @app.post("/control/key")
    async def control_key() -> JSONResponse:
        # Clients always authenticate to loopback, even before the first VM starts.
        return JSONResponse(
            {"ok": True, "code": "key", "scope": "local", "key": control.local_key, "base": cfg.page_url + "v1"},
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/control/quit")
    async def control_quit() -> JSONResponse:
        if shutdown_fn is not None:
            threading.Timer(0.15, shutdown_fn).start()
        return JSONResponse({"ok": True, "code": "quitting"}, headers={"Cache-Control": "no-store"})

    @app.post("/control/colab/{action}")
    async def control_colab(action: str) -> JSONResponse:
        actions = {
            "install": control.colab_install,
            "connect": control.colab_connect,
            "cancel": control.colab_cancel,
            "check": control.colab_check,
            "disconnect": control.colab_disconnect,
        }
        fn = actions.get(action)
        if fn is None:
            return JSONResponse({"error": {"message": "no such route", "path": f"/control/colab/{action}"}}, status_code=404)
        res = fn()
        return JSONResponse(res, status_code=200 if res.get("ok") else 409, headers={"Cache-Control": "no-store"})

    # ---- llama.cpp WebUI bridge endpoints -------------------------------- #

    @app.get("/props")
    async def props() -> JSONResponse:
        st = control.status()
        server = st.get("server") or {}
        n_ctx = webui_ctx(server, cfg.ctx_default)
        vision = bool((server.get("vision") or {}).get("available"))
        name = _display_model(st["live_model"]) or "collabosm"
        return JSONResponse(
            {
                "model_path": name,
                "n_ctx": n_ctx,
                "default_generation_settings": {"n_ctx": n_ctx},
                "modalities": {"vision": vision, "audio": False},
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/slots")
    async def slots() -> JSONResponse:
        st = control.status()
        busy = st["stage"] in ("requesting", "uploading", "bootstrapping", "loading", "stopping")
        return JSONResponse([{"id": 0, "is_processing": busy}], headers={"Cache-Control": "no-store"})

    @app.api_route("/tools", methods=["GET", "POST"])
    async def tools() -> JSONResponse:
        return JSONResponse([], headers={"Cache-Control": "no-store"})

    # ---- OpenAI-compatible async SSE proxy ------------------------------- #

    async def _proxy(request: Request, body: bytes | None = None) -> Response:
        supplied = request.headers.get("authorization", "").removeprefix("Bearer ")
        browser_ok = secrets.compare_digest(request.cookies.get("collabosm-session", ""), browser_session)
        scoped = (request.url.path in ("/v1/chat/completions", "/v1/responses", "/v1/models", "/models")
                  and secrets.compare_digest(supplied.encode(), inference_key.encode()))
        if not browser_ok and not scoped and not secrets.compare_digest(supplied.encode(), control.local_key.encode()):
            return JSONResponse({"error": {"message": "Invalid local API key", "type": "authentication_error"}},
                                status_code=401, headers={"Cache-Control": "no-store"})
        live = control.backend_base()
        request_epoch = control.epoch
        path = "/v1/models" if request.url.path == "/models" else request.url.path
        if live is None:
            if request.method == "GET" and path == "/v1/models" and "embed=1" in (
                request.headers.get("referer") or ""
            ):
                return JSONResponse({"object": "list", "data": []}, headers={"Cache-Control": "no-store"})
            return JSONResponse(
                {"error": {"message": NO_LIVE_SESSION_MSG, "type": "no_live_session"}},
                status_code=503,
                headers={"Cache-Control": "no-store"},
            )

        query = f"?{request.url.query}" if request.url.query else ""
        target_url = f"{live}{path}{query}"
        room = None
        if browser_ok and path.endswith("/chat/completions"):
            with contextlib.suppress(ValueError, KeyError):
                rid = UUID(request.headers["x-collabosm-room"])
                candidate = app.state.chat_rooms.get(rid)
                if candidate and candidate.tab == UUID(request.headers["x-collabosm-tab"]):
                    room = candidate
        fwd_headers: dict[str, str] = {}
        for k, v in request.headers.items():
            kl = k.lower()
            if kl.startswith("x-collabosm-") or kl in ("host", "content-length", "accept-encoding", "connection", "cookie", "authorization"):
                continue
            fwd_headers[k] = v
        vm_key = control.api_key()
        if vm_key:
            fwd_headers["Authorization"] = f"Bearer {vm_key}"

        meter = (
            Meter()
            if request.method == "POST" and path.endswith(("/chat/completions", "/responses"))
            else None
        )

        # Tests/embedders may run ASGI without a lifespan. They still own a bounded client.
        pool = getattr(request.app.state, "upstream", None)
        ephemeral = pool is None
        client = pool if pool is not None else _inference_client(cfg)
        try:
            req = client.build_request(request.method, target_url, headers=fwd_headers, content=body)
            req.headers.pop("cookie", None)  # Pool connections, never caller or backend cookies.
            resp = await client.send(req, stream=True)
        except asyncio.CancelledError:
            if ephemeral:
                await client.aclose()
            raise
        except httpx.HTTPError:
            if ephemeral:
                await client.aclose()
            return JSONResponse(
                {"error": {"message": "Upstream unavailable", "type": "upstream_error"}},
                status_code=502,
                headers={"Cache-Control": "no-store"},
            )

        resp_headers = {
            k: v
            for k, v in resp.headers.items()
            if k.lower() not in ("content-length", "content-encoding", "transfer-encoding", "connection", "set-cookie")
            and not k.lower().startswith("access-control-")
        }
        ctype = resp.headers.get("content-type") or ""
        if "text/event-stream" in ctype:

            async def stream_sse() -> AsyncIterator[bytes]:
                if room:
                    room.feed.preview = ""
                    room.feed.emit("generation", {"state": "started", "model": GWEN})
                try:
                    async with contextlib.aclosing(_sse_with_heartbeat(resp, meter)) as events:
                        async for event in events:
                            if room and time.monotonic() - room.updated < 12:
                                room.feed.chunk(event)
                            yield _public_event(event) if meter is not None else event
                finally:
                    if room:
                        room.feed.emit("generation", {"state": "ended"})
                    await resp.aclose()
                    if ephemeral:
                        await client.aclose()
                    measured = meter.result() if meter is not None else None
                    if measured:
                        control.note_metrics(measured, epoch=request_epoch)

            return StreamingResponse(stream_sse(), status_code=resp.status_code, headers=resp_headers)

        try:
            data = await resp.aread()
        except httpx.HTTPError:
            return JSONResponse(
                {"error": {"message": "Upstream body interrupted", "type": "upstream_error"}},
                status_code=502,
                headers={"Cache-Control": "no-store"},
            )
        finally:
            await resp.aclose()
            if ephemeral:
                await client.aclose()
        if meter is not None:
            meter.whole(data)
            measured = meter.result()
            if measured:
                control.note_metrics(measured, epoch=request_epoch)
        if request.method == "GET" and path == "/v1/models" and resp.status_code == 200:
            data = _enrich_models_payload(data, control)
        elif meter is not None:
            data = _public_response(data)
        return Response(content=data, status_code=resp.status_code, headers=resp_headers)

    @app.api_route("/v1/{rest:path}", methods=["GET", "POST"])
    @app.api_route("/models/{rest:path}", methods=["GET", "POST"])
    @app.api_route("/cors-proxy", methods=["GET", "POST"])
    async def proxy_routes(request: Request) -> Response:
        body: bytes | None = None
        if request.method == "POST":
            body = await request.body()
            if request.scope.get("gwen_waiting"):
                while control.recovering():
                    if await request.is_disconnected():
                        return Response(status_code=499)
                    await asyncio.sleep(1)
                control.request_started()
                request.scope["gwen_resumed"] = True
            path = request.url.path
            if body and path.endswith(("/chat/completions", "/responses")):
                with contextlib.suppress(ValueError, TypeError):
                    payload = json.loads(body)
                    if isinstance(payload, dict):
                        status = control.inference_snapshot()
                        model = status["live_model"] if status["stage"] == "ready" else None
                        if path.endswith("/chat/completions") or (payload.get("model") in (QWEN4_ALIAS, GWEN) and _is_qwen4(model)):
                            if model:
                                payload["model"] = model
                            attribute_messages(payload.get("input" if path.endswith("/responses") else "messages"))
                            if _is_qwen4(payload.get("model")) or (model and (status.get("runtime_configuration") or {}).get("ENGINE") == "basalt-qwen4"):
                                identity = notebook.identity()["identity"]
                                for phrase in ("petrol blue #2F6F6F", "indigo #110E3F"):
                                    identity = identity.replace(phrase, "current chat color " + app.state.gwen_color)
                                apply_identity(payload, path.endswith("/responses"), identity)
                            control.note_outgoing_model(payload.get("model"))
                            runtime = status.get("runtime_configuration") or {}
                            tools = payload.get("tools")
                            if runtime.get("ENGINE") == "basalt-qwen4" and isinstance(tools, list):
                                # The Qwen4 encoder writes these objects into the prompt in insertion order.
                                for index, tool in enumerate(tools):
                                    if isinstance(tool, dict) and tool.get("type") == "function":
                                        tools[index] = json.loads(json.dumps(tool, sort_keys=True))
                            body = json.dumps(payload).encode("utf-8")
            control.touch()
        return await _proxy(request, body=body)

    @app.get("/models")
    async def list_models_compat(request: Request) -> Response:
        return await _proxy(request)

    # ---- Shell & Vendored llama.cpp WebUI static serving ----------------- #

    def _safe_file(target: Path, *, no_store: bool = False) -> Response:
        resolved = target.resolve()
        if not resolved.is_relative_to(ASSETS_DIR.resolve()):
            return JSONResponse({"error": {"message": "path escapes assets root"}}, status_code=403)
        if not resolved.is_file():
            resolved = UPSTREAM_DIR / "index.html"
            no_store = True
        headers = {"Cache-Control": "no-store" if no_store or resolved.suffix == ".html" else "public, max-age=3600"}
        return FileResponse(resolved, headers=headers)

    @app.get("/_app/immutable/collabosm-live.js")
    def integrated_ui() -> Response:
        return Response(webui_bundle(), media_type="text/javascript", headers={"Cache-Control": "no-store"})

    def panel_page(request: Request):
        html = SHELL_HTML.read_text(encoding="utf-8").replace("<head>", '<head><meta name="collabosm-ui" content="' +
                                                            manifest()["ui"] + '">')
        response = Response(html, media_type="text/html", headers={"Cache-Control": "no-store"})
        profile_cookie(request, response)
        return response

    @app.get("/")
    async def root_page(request: Request) -> Response:
        target = UPSTREAM_DIR / "index.html" if request.query_params.get("embed") == "1" else SHELL_HTML
        if target == SHELL_HTML:
            response = panel_page(request)
        else:
            page = target.read_text(encoding="utf-8").replace(BUNDLE, "_app/immutable/collabosm-live.js")
            response = Response(page, media_type="text/html", headers={"Cache-Control": "no-store"})
        response.set_cookie("collabosm-session", browser_session, httponly=True, samesite="strict")
        return response

    @app.get("/shell")
    @app.get("/shell/")
    async def shell_page(request: Request) -> Response:
        response = panel_page(request)
        response.set_cookie("collabosm-session", browser_session, httponly=True, samesite="strict")
        return response

    @app.get("/collabosm-icon.svg")
    async def icon_svg() -> Response:
        return _safe_file(ICONS_DIR / "collabosm.svg")

    @app.get("/collabosm-icon.png")
    async def icon_png() -> Response:
        return _safe_file(ICONS_DIR / "collabosm.png")

    @app.get("/control.css")
    async def control_css() -> Response:
        return _safe_file(ASSETS_DIR / "control.css", no_store=True)

    @app.get("/control.js")
    async def control_js() -> Response:
        return _safe_file(ASSETS_DIR / "control.js", no_store=True)

    @app.get("/{asset_path:path}")
    async def upstream_assets(asset_path: str) -> Response:
        return _safe_file(UPSTREAM_DIR / asset_path)

    return app
