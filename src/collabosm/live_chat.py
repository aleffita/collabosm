"""A short-lived mailbox for a single opted-in WebUI branch. No history database."""
from __future__ import annotations

import hashlib
import secrets
import time
from typing import Literal
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from collabosm.chat_state import PROTOCOL, Storage
from collabosm.config import ASSETS_DIR, UPSTREAM_DIR
from collabosm.room_stream import Feed

BUNDLE = "_app/immutable/bundle.WnBO6OxH.js"
DIGEST = "0108a11b8b5f3b507be093acd1df0da878505da7abcce1a7e7d61c3681d5e31f"


def webui_bundle() -> bytes:
    raw = (UPSTREAM_DIR / BUNDLE).read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise RuntimeError("Review the llama-ui adapter against the new WebUI pin")
    # Keep upstream files untouched. Pass attribution to the very same Dexie
    # transaction that inserts the user message, including before streaming.
    patches = {
        b"const ie={...FT()};k&&n&&": b"const ie={...FT(),...gwenStreamHeaders(n)};k&&n&&",
        b"function RWt(t){So(": b"function RWt(t){gwenDraftBind(t);So(",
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
    return (raw + b"\n;\n" + (ASSETS_DIR / "drafts.js").read_bytes()
            + b"\n;\n" + (ASSETS_DIR / "live-chat.js").read_bytes())


class Presence(BaseModel):
    tab: UUID
    head: str = Field(min_length=1, max_length=128)
    role: str = Field(max_length=32)
    text: str = Field(max_length=32000)
    busy: bool
    tool: bool = False
    speaker: str = Field(default="", max_length=40)
    posted: str = Field(default="", max_length=16032)
    posted_id: str = Field(default="", max_length=128)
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
    def __init__(self, tab: UUID, room: UUID, storage: Storage):
        self.room, self.storage, self.feed = room, storage, Feed()
        self.last_post = ""
        self.members: dict[UUID, Member] = {}
        self.members.update({UUID(mid): Member(name=n, color=c) for mid, n, c in storage.members(room)})
        self.tab = tab
        self.updated = time.monotonic()
        self.state: dict = {}
        self.turn: Turn | None = None
        self.phase = "idle"
        self.seen: dict[UUID, str] = {}
        self.queued = 0.0

    def snapshot(self):
        return {**self.state, "members": list(self.members_payload()), "phase": self.phase,
                "online": time.monotonic() - self.updated < 12, "turn_id": str(next(reversed(self.seen), "")) or None,
                "protocol": PROTOCOL, "events": f"/control/live/{self.room}/events"}

    def members_payload(self):
        return [m.model_dump() for m in self.members.values()]

    def transition(self, state):
        self.phase = state
        if self.turn:
            self.storage.record(self.room, self.turn.id, self.seen[self.turn.id], state)
            self.feed.emit("turn", {"phase": state, "turn_id": str(self.turn.id)})

    def expire(self):
        if self.phase == "queued" and time.monotonic() - self.queued > 20:
            self.transition("expired")
            self.turn = None

    def post(self, turn: Turn):
        self.expire()
        if turn.member not in self.members:
            raise HTTPException(403, "Join this thread before sending")
        digest = hashlib.sha256(turn.model_dump_json().encode()).hexdigest()
        existing = self.storage.receipt(self.room, turn.id)
        if existing:
            if existing[0] != digest:
                raise HTTPException(409, "Reused turn ID")
            return {"id": turn.id, "duplicate": True, "phase": existing[1]}
        if not turn.text.strip() or len(self.seen) >= 1024:
            raise HTTPException(422, "Empty turn or mailbox limit")
        if (self.phase in ("queued", "claimed") or self.state.get("busy")
                or self.state.get("head") != turn.head or time.monotonic() - self.updated > 12):
            raise HTTPException(409, "Stale, busy or offline branch")
        self.seen[turn.id] = digest
        self.turn = turn
        self.transition("queued")
        self.queued = time.monotonic()
        return {"id": turn.id, "duplicate": False}

    def poll(self, p: Presence):
        self.expire()
        if p.tab != self.tab:
            if time.monotonic() - self.updated < 15:
                raise HTTPException(409, "Another tab owns this thread")
            self.tab = p.tab
            if self.phase in ("queued", "claimed"):
                self.transition("interrupted")
                self.turn = None
        self.updated = time.monotonic()
        previous = self.state
        self.state = p.model_dump(exclude={"tab", "finished", "outcome", "posted", "speaker", "posted_id"})
        if p.posted_id and p.posted_id != self.last_post:
            if self.last_post:
                self.feed.emit("message", {"id": p.posted_id, "speaker": p.speaker, "text": p.posted})
            self.last_post = p.posted_id
        if self.turn and self.phase == "claimed" and p.finished == self.turn.id:
            self.transition(p.outcome or "failed")
            self.turn = None
        if previous != self.state:
            self.feed.emit("status", {k: v for k, v in self.snapshot().items() if k != "text"})
            if p.text and p.role == "assistant" and not p.busy and (
                    p.text != previous.get("text") or p.head != previous.get("head")):
                self.feed.preview = ""
                self.feed.emit("answer", {"head": p.head, "text": p.text})
        if self.turn and self.phase == "queued":
            if self.turn.head != p.head or p.busy:
                self.transition("conflict")
                self.turn = None
            else:
                self.transition("claimed")
                return {"turn": self.turn, "author": self.members[self.turn.member]}
        return {}


def install_chat(app: FastAPI, cookie: str, key: str, storage: Storage, chat_key: str):
    threads: dict[UUID, Thread] = {}
    app.state.chat_rooms = threads

    def guard(request: Request, web=False):
        now = time.monotonic()
        for tid in list(threads):
            if now - threads[tid].updated > 900:
                threads[tid].feed.closed = True
                threads[tid].feed.signal.set()
                del threads[tid]
        if web:
            ok = secrets.compare_digest(request.cookies.get("collabosm-session", "").encode(), cookie.encode())
        else:
            supplied = request.headers.get("authorization", "").encode()
            ok = any(secrets.compare_digest(supplied, ("Bearer " + k).encode()) for k in (key, chat_key))
        if not ok:
            raise HTTPException(401, "Unauthorized")

    @app.get("/control/live")
    async def rooms(request: Request):
        guard(request)
        return {"protocol": PROTOCOL, "discovery": "/.well-known/collabosm", "rooms": [{"thread": tid, "busy": t.state.get("busy"), "members": list(t.members.values())}
                          for tid, t in threads.items() if time.monotonic() - t.updated < 12]}

    @app.post("/control/live/{thread}/join")
    async def join(thread: UUID, member: Member, request: Request):
        from uuid import uuid4

        guard(request)
        t = threads.get(thread)
        if not t or time.monotonic() - t.updated >= 12:
            raise HTTPException(409, "Open the live conversation first")
        extra = {"events": f"/control/live/{thread}/events", "protocol": PROTOCOL,
                 "discovery": "/.well-known/collabosm", "resume": "Last-Event-ID"}
        name = member.name.strip().casefold()
        if name in ("alefita", "gwen", "system", "assistant", "user", "tool"):
            raise HTTPException(409, "Reserved name")
        for mid, other in t.members.items():
            if other == member:
                return {**extra, "member": mid, "profile": other}
            if name == other.name.strip().casefold() or member.color.lower() == other.color.lower():
                raise HTTPException(409, "Name or color already in use")
        if len(t.members) >= 32:
            raise HTTPException(429, "Member limit")
        mid = uuid4()
        storage.join(thread, mid, member)
        t.members[mid] = member
        t.feed.emit("join", member.model_dump())
        return {**extra, "member": mid, "profile": member}

    @app.get("/control/live/{thread}/events")
    async def events(thread: UUID, request: Request):
        guard(request)
        t = threads.get(thread)
        if not t:
            raise HTTPException(404, "Room offline")
        return StreamingResponse(t.feed.subscribe(request.headers.get("last-event-id"), t.snapshot),
                                 media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})

    @app.get("/control/live/{thread}/receipts/{turn_id}")
    async def receipt(thread: UUID, turn_id: UUID, request: Request):
        guard(request)
        record = storage.receipt(thread, turn_id)
        return {"id": turn_id, "phase": record[1] if record else "unknown"}

    @app.post("/control/live/{thread}/poll")
    async def poll(thread: UUID, presence: Presence, request: Request):
        guard(request, True)
        if len(threads) >= 16 and thread not in threads:
            raise HTTPException(429, "Too many threads")
        if thread not in threads:
            threads[thread] = Thread(presence.tab, thread, storage)
        return threads[thread].poll(presence)

    @app.get("/control/live/{thread}")
    async def status(thread: UUID, request: Request):
        guard(request)
        t = threads.get(thread)
        if not t:
            raise HTTPException(404, "Open this conversation in live mode")
        t.expire()
        return t.snapshot()

    @app.post("/control/live/{thread}/turns", status_code=202)
    async def submit(thread: UUID, turn: Turn, request: Request):
        guard(request)
        if thread not in threads:
            raise HTTPException(404, "No connected conversation")
        return threads[thread].post(turn)
