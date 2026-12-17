"""A short-lived mailbox for a single opted-in WebUI branch. No history database."""
from __future__ import annotations

import hashlib
import secrets
import time
from typing import Literal
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from collabosm.config import ASSETS_DIR, UPSTREAM_DIR

BUNDLE = "_app/immutable/bundle.WnBO6OxH.js"
DIGEST = "0108a11b8b5f3b507be093acd1df0da878505da7abcce1a7e7d61c3681d5e31f"


def webui_bundle() -> bytes:
    raw = (UPSTREAM_DIR / BUNDLE).read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise RuntimeError("Review the llama-ui adapter against the new WebUI pin")
    # Keep upstream files untouched. Pass attribution to the very same Dexie
    # transaction that inserts the user message, including before streaming.
    patches = {
        b"async sendMessage(e,r){if(!e.trim()": b"async sendMessage(e,r,member){if(!e.trim()",
        b'Jf.TEXT,l??"-1",a);s&&e': b'Jf.TEXT,l??"-1",a,void 0,member);s&&e',
        b'async addMessage(e,r,n=Jf.TEXT,i="-1",a,s)': b'async addMessage(e,r,n=Jf.TEXT,i="-1",a,s,member)',
        b"extra:a,isSynthetic:s,role:e": b"extra:a,collabosmMember:member,isSynthetic:s,role:e",
        b"var f=IYt(),p=te(f);": b"var f=IYt(),p=te(f);Kt(()=>gwenLabel(f,e.message,false));",
        b"var A=_Yt();let R;": b"var A=_Yt();Kt(()=>gwenLabel(A,e.message,true));let R;",
        b"get displayedModel(){return E(h)}": b"get displayedModel(){return gwenDisplay(E(h))}",
    }
    for before, after in patches.items():
        if raw.count(before) != 1:
            raise RuntimeError("Incompatible llama-ui chat bindings")
        raw = raw.replace(before, after)
    return raw + b"\n;\n" + (ASSETS_DIR / "live-chat.js").read_bytes()


class Presence(BaseModel):
    tab: UUID
    head: str = Field(min_length=1, max_length=128)
    role: str = Field(max_length=32)
    text: str = Field(max_length=32000)
    busy: bool
    tool: bool = False
    finished: UUID | None = None
    outcome: Literal["completed", "failed", "conflict"] | None = None


class Member(BaseModel):
    name: str = Field(pattern=r"^[\p{L}\p{N}][\p{L}\p{N} _.-]{0,31}$")
    color: str = Field(pattern="^#[0-9a-fA-F]{6}$")


class Turn(BaseModel):
    member: UUID
    id: UUID
    head: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=16000)


class Thread:
    def __init__(self, tab: UUID):
        self.members: dict[UUID, Member] = {}
        self.tab = tab
        self.updated = time.monotonic()
        self.state: dict = {}
        self.turn: Turn | None = None
        self.phase = "idle"
        self.seen: dict[UUID, str] = {}
        self.queued = 0.0

    def expire(self):
        if self.phase == "queued" and time.monotonic() - self.queued > 20:
            self.phase = "expired"
            self.turn = None

    def post(self, turn: Turn):
        self.expire()
        if turn.member not in self.members:
            raise HTTPException(403, "Join this thread before sending")
        digest = hashlib.sha256(turn.model_dump_json().encode()).hexdigest()
        if turn.id in self.seen:
            if self.seen[turn.id] != digest:
                raise HTTPException(409, "Reused turn ID")
            return {"id": turn.id, "duplicate": True}
        if not turn.text.strip() or len(self.seen) >= 1024:
            raise HTTPException(422, "Empty turn or mailbox limit")
        if (self.phase in ("queued", "claimed") or self.state.get("busy")
                or self.state.get("head") != turn.head or time.monotonic() - self.updated > 12):
            raise HTTPException(409, "Stale, busy or offline branch")
        self.seen[turn.id] = digest
        self.turn = turn
        self.phase = "queued"
        self.queued = time.monotonic()
        return {"id": turn.id, "duplicate": False}

    def poll(self, p: Presence):
        self.expire()
        if p.tab != self.tab:
            if time.monotonic() - self.updated < 15:
                raise HTTPException(409, "Another tab owns this thread")
            self.tab = p.tab
            if self.phase in ("queued", "claimed"):
                self.phase = "interrupted"
                self.turn = None
        self.updated = time.monotonic()
        self.state = p.model_dump(exclude={"tab", "finished", "outcome"})
        if self.turn and self.phase == "claimed" and p.finished == self.turn.id:
            self.phase = p.outcome or "failed"
            self.turn = None
        if self.turn and self.phase == "queued":
            if self.turn.head != p.head or p.busy:
                self.phase = "conflict"
                self.turn = None
            else:
                self.phase = "claimed"
                return {"turn": self.turn, "author": self.members[self.turn.member]}
        return {}


def install_chat(app: FastAPI, cookie: str, key: str):
    threads: dict[UUID, Thread] = {}

    def guard(request: Request, web=False):
        now = time.monotonic()
        for tid in list(threads):
            if now - threads[tid].updated > 900:
                del threads[tid]
        if web:
            ok = secrets.compare_digest(request.cookies.get("collabosm-session", "").encode(), cookie.encode())
        else:
            ok = secrets.compare_digest(request.headers.get("authorization", "").encode(), ("Bearer " + key).encode())
        if not ok:
            raise HTTPException(401, "Unauthorized")

    @app.get("/control/live")
    async def rooms(request: Request):
        guard(request)
        return {"rooms": [{"thread": tid, "busy": t.state.get("busy"), "members": list(t.members.values())}
                          for tid, t in threads.items() if time.monotonic() - t.updated < 12]}

    @app.post("/control/live/{thread}/join")
    async def join(thread: UUID, member: Member, request: Request):
        from uuid import uuid4

        guard(request)
        t = threads.get(thread)
        if not t or time.monotonic() - t.updated >= 12:
            raise HTTPException(409, "Open the live conversation first")
        name = member.name.strip().casefold()
        if name in ("alefita", "gwen", "system", "assistant", "user", "tool"):
            raise HTTPException(409, "Reserved name")
        for mid, other in t.members.items():
            if other == member:
                return {"member": mid, "profile": other}
            if name == other.name.strip().casefold() or member.color.lower() == other.color.lower():
                raise HTTPException(409, "Name or color already in use")
        if len(t.members) >= 32:
            raise HTTPException(429, "Member limit")
        mid = uuid4()
        t.members[mid] = member
        return {"member": mid, "profile": member}

    @app.post("/control/live/{thread}/poll")
    async def poll(thread: UUID, presence: Presence, request: Request):
        guard(request, True)
        if len(threads) >= 16 and thread not in threads:
            raise HTTPException(429, "Too many threads")
        return threads.setdefault(thread, Thread(presence.tab)).poll(presence)

    @app.get("/control/live/{thread}")
    async def status(thread: UUID, request: Request):
        guard(request)
        t = threads.get(thread)
        if not t:
            raise HTTPException(404, "Open this conversation in live mode")
        t.expire()
        return {**t.state, "members": list(t.members.values()), "phase": t.phase, "online": time.monotonic() - t.updated < 12,
                "turn_id": next(reversed(t.seen), None)}

    @app.post("/control/live/{thread}/turns", status_code=202)
    async def submit(thread: UUID, turn: Turn, request: Request):
        guard(request)
        if thread not in threads:
            raise HTTPException(404, "No connected conversation")
        return threads[thread].post(turn)
