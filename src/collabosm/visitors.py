"""Small, room-scoped human client. No access to the panel or operator identity."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import re
import secrets
import time
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from collabosm.config import ASSETS_DIR
from collabosm.guest_tunnel import GuestTunnel


class PublicMessage(BaseModel):
    id: str = Field(min_length=1, max_length=128)
    speaker: str = Field(max_length=48)
    kind: str = Field(pattern="^(model|human)$")
    color: str = Field(pattern="^#[0-9A-Fa-f]{6}$")
    text: str = Field(max_length=2_000_000)


class Post(BaseModel):
    id: UUID
    head: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=16000)


def signature(invite, member):
    return hmac.digest(invite.encode(), str(member).encode(), "sha256").hex()


def visitors(app, storage, threads, guard):
    from collabosm.live_chat import Member, Turn, distinct_color

    public = APIRouter()

    def room(thread):
        t = threads.get(thread)
        if not t or time.monotonic() - t.updated >= 12:
            raise HTTPException(409, "Room offline")
        return t

    def bearer(request):
        return request.headers.get("authorization", "").removeprefix("Bearer ")

    def participant(thread, request):
        t = room(thread)
        raw, _, proof = bearer(request).partition(".")
        try:
            mid = UUID(raw)
        except ValueError:
            raise HTTPException(401, "Join with an invitation") from None
        if (
            not t.invite
            or mid not in t.humans
            or not secrets.compare_digest(proof.encode(), signature(t.invite, mid).encode())
        ):
            raise HTTPException(401, "Receipt expired")
        return t, mid

    @app.post("/control/live/{thread}/invite")
    async def invite(thread: UUID, request: Request, revoke: bool = False):
        guard(request, True)
        if request.headers.get("sec-fetch-site") != "same-origin":
            raise HTTPException(403, "Panel only")
        t = threads.get(thread) if revoke else room(thread)
        token = storage.invitation(thread, "revoke" if revoke else "create")
        if t:
            t.invite = token
            if revoke:
                t.history = []
                t.history_key = None
                t.feed.signal.set()
                t.feed.emit("closed_invitation", {})
        if revoke:
            await tunnel.close(thread)
        return {"path": f"/guest#{thread}/{token}" if token else None}

    @app.post("/control/live/{thread}/share")
    async def share(thread: UUID, request: Request):
        guard(request, True)
        if request.headers.get("sec-fetch-site") != "same-origin":
            raise HTTPException(403, "Panel only")
        t = room(thread)
        token = t.invite = storage.invitation(thread, "create")
        base = await tunnel.open(thread)
        if t.invite != token:
            raise HTTPException(409, "Invitation changed")
        return {
            "watch": f"{base}/guest#{thread}/{signature(token, 'watch')}/watch",
            "join": f"{base}/guest#{thread}/{token}/join",
        }

    @public.get("/guest/assets/{name}")
    async def asset(name: str):
        if name in {"avatar.png", "mark.svg", "wordmark.svg", "gwen.png"}:
            path = ASSETS_DIR / "brand" / name
        elif name in {"markdown-it.min.js", "katex.min.js", "render.js"}:
            path = ASSETS_DIR / "guest" / name
        else:
            raise HTTPException(404)
        return FileResponse(path)

    @app.post("/control/live/{thread}/history")
    async def publish_history(
        thread: UUID, tab: UUID, request: Request, head: str, rows: list[PublicMessage]
    ):
        guard(request, True)
        t = room(thread)
        if not t.invite or t.tab != tab or t.state.get("head") != head or t.state.get("busy"):
            raise HTTPException(409, "Branch changed")
        if len(rows) > 20000 or sum(len(m.text) for m in rows) > 24_000_000:
            raise HTTPException(413)
        t.history = [
            {**m.model_dump(), "text": re.sub(r"<think>.*?(?:</think>|$)", "", m.text, flags=re.S | re.I)}
            for m in rows
        ]
        t.history_key = head
        t.feed.emit("history", {"revision": head})
        return {"count": len(t.history)}

    @public.get("/guest/{thread}/history")
    async def history(thread: UUID, request: Request):
        t = room(thread)
        if not t.invite or not secrets.compare_digest(
            bearer(request).encode(), signature(t.invite, "watch").encode()
        ):
            participant(thread, request)
        return Response(
            json.dumps({"revision": t.history_key, "messages": t.history}, ensure_ascii=False),
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    @public.get("/guest")
    def page():
        return FileResponse(
            ASSETS_DIR / "guest.html",
            headers={
                "Cache-Control": "no-store",
                "Referrer-Policy": "no-referrer",
                "X-Frame-Options": "DENY",
            },
        )

    @public.post("/guest/{thread}/join")
    async def join(thread: UUID, request: Request, body: dict[str, str]):
        t = room(thread)
        if not t.invite or not secrets.compare_digest(t.invite.encode(), bearer(request).encode()):
            raise HTTPException(401, "Invitation expired")
        try:
            person = Member.model_validate(body)
        except ValueError:
            raise HTTPException(422, "Check your nickname and color") from None
        if len(t.members) >= 128:
            raise HTTPException(429, "Room full")
        if person.name.strip().casefold() in ("system", "assistant", "user", "tool"):
            raise HTTPException(409, "Reserved name")
        person.name = person.name.strip()
        person.color = distinct_color(t.palette(), person.color)
        mid = uuid4()
        storage.join(thread, mid, person, human=True)
        t.members[mid] = person
        t.humans.add(mid)
        profile = t.profile(mid)
        t.feed.emit("join", profile)
        return {"receipt": f"{mid}.{signature(t.invite, mid)}", "profile": profile}

    @public.get("/guest/{thread}/events")
    async def events(thread: UUID, request: Request):
        t, mid = participant(thread, request)
        token = t.invite

        async def stream():
            yield "event: profile\ndata: " + json.dumps(t.profile(mid)) + "\n\n"
            async for frame in t.feed.subscribe(request.headers.get("last-event-id"), t.snapshot):
                if token != t.invite or time.monotonic() - t.updated >= 12:
                    return
                yield frame

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"}
        )

    @public.post("/guest/{thread}/send", status_code=202)
    async def send(thread: UUID, request: Request, body: Post):
        t, mid = participant(thread, request)
        return t.post(Turn(member=mid, **body.model_dump()))

    @public.post("/guest/{thread}/typing")
    async def typing(thread: UUID, request: Request, held: bool = True):
        t, mid = participant(thread, request)
        return t.activity(mid, "digitando" if held else "", 8)

    @public.get("/guest/{thread}/sync")
    async def sync(thread: UUID, request: Request):
        """Finite, cursor-based frames for Quick Tunnels, which do not support SSE."""
        t = room(thread)
        token = t.invite
        if not token:
            raise HTTPException(401, "Invitation expired")
        viewer = secrets.compare_digest(bearer(request).encode(), signature(token, "watch").encode())
        if viewer:
            profile = {"watch": True}
        else:
            _, mid = participant(thread, request)
            profile = t.profile(mid)
        feed = t.feed
        cursor = request.headers.get("last-event-id", "")
        if cursor == f"{feed.epoch}-{feed.cursor}":
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(feed.signal.wait(), 9)
        if feed.cursor and feed.preview:
            await asyncio.sleep(0.12)
        if t.invite != token or feed.closed:
            raise HTTPException(401, "Invitation expired")
        room(thread)
        frames = ["event: profile\ndata: " + json.dumps(profile) + "\n\n"]
        if cursor != f"{feed.epoch}-{feed.cursor}":
            async for frame in feed.subscribe(cursor, t.snapshot):
                frames.append(frame)
                if frame.startswith(f"id: {feed.epoch}-{feed.cursor}\n"):
                    break
        return Response("".join(frames), media_type="text/plain", headers={"Cache-Control": "no-store"})

    tunnel = app.state.guest_tunnel = GuestTunnel(public)
    app.include_router(public)
