"""One optional Quick Tunnel to a separate, guest-only ASGI app on a random loopback port."""

from __future__ import annotations

import asyncio
import contextlib
import re
import shutil
import socket
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response


class GuestTunnel:
    def __init__(self, router):
        self.app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
        self.app.include_router(router)
        self.lock = asyncio.Lock()
        self.rooms = set()
        self.proc = self.server = self.task = self.reader = None
        self.url = None

        @self.app.middleware("http")
        async def limited(request: Request, call_next):
            path = request.url.path
            if path != "/guest" and not path.startswith("/guest/assets/"):
                parts = path.split("/")
                if (
                    len(parts) != 4
                    or parts[1] != "guest"
                    or parts[2] not in self.rooms
                    or parts[3] not in ("sync", "join", "send", "typing", "history")
                ):
                    return Response(status_code=404)
            if request.method == "POST":
                size = request.headers.get("content-length", "")
                if not size.isdecimal() or len(size) > 6 or int(size) > 120000:
                    return Response(status_code=413)
                if "transfer-encoding" in request.headers:
                    return Response(status_code=400)
                if request.headers.get("origin", self.url) != self.url:
                    return Response(status_code=403)
            r = await call_next(request)
            r.headers["Cache-Control"] = "no-store, private"
            r.headers["X-Content-Type-Options"] = "nosniff"
            return r

    async def _drain(self, result):
        candidate = None
        async for line in self.proc.stderr:
            match = re.search(rb"https://[a-z0-9-]+\.trycloudflare\.com", line)
            if match:
                candidate = match[0].decode()
            if candidate and b"Registered tunnel connection" in line and not result.done():
                result.set_result(candidate)
        if not result.done():
            result.set_exception(RuntimeError("Tunnel closed"))

    async def _launch(self, binary):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        cfg = uvicorn.Config(
            self.app,
            lifespan="off",
            access_log=False,
            log_config=None,
            proxy_headers=False,
            limit_concurrency=64,
            timeout_graceful_shutdown=2,
        )
        self.server = uvicorn.Server(cfg)
        self.server.capture_signals = contextlib.nullcontext
        self.server.install_signal_handlers = lambda: None
        self.task = asyncio.create_task(self.server.serve(sockets=[sock]))
        while not self.server.started:
            if self.task.done():
                raise RuntimeError("Guest listener failed")
            await asyncio.sleep(0.03)
        self.proc = await asyncio.create_subprocess_exec(
            binary,
            "tunnel",
            "--no-autoupdate",
            "--protocol",
            "http2",
            "--url",
            f"http://127.0.0.1:{port}",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        result = asyncio.get_running_loop().create_future()
        self.reader = asyncio.create_task(self._drain(result))
        self.url = await result

    async def open(self, room):
        async with self.lock:
            if not self.url or self.proc.returncode is not None or self.task.done():
                await self._stop()
                binary = shutil.which("cloudflared") or str(Path.home() / ".local/bin/cloudflared")
                if not Path(binary).is_file():
                    raise HTTPException(503, "cloudflared missing")
                try:
                    await asyncio.wait_for(self._launch(binary), 55)
                except (OSError, RuntimeError, TimeoutError) as exc:
                    await self._stop()
                    raise HTTPException(503, "Cloudflare unavailable") from exc
                except asyncio.CancelledError:
                    await self._stop()
                    raise
            self.rooms.add(str(room))
            return self.url

    async def close(self, room=None):
        async with self.lock:
            if room is None:
                self.rooms.clear()
            else:
                self.rooms.discard(str(room))
            if not self.rooms:
                await self._stop()

    async def _stop(self):
        self.url = None
        if self.proc and self.proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                self.proc.terminate()
                try:
                    await asyncio.wait_for(self.proc.wait(), 3)
                except TimeoutError:
                    self.proc.kill()
                    await self.proc.wait()
        if self.reader:
            self.reader.cancel()
            await asyncio.gather(self.reader, return_exceptions=True)
        if self.task:
            self.server.should_exit = True
            await asyncio.gather(self.task, return_exceptions=True)
        self.proc = self.server = self.task = self.reader = None
