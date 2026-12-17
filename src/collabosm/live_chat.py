"""A short-lived mailbox for a single opted-in WebUI branch. No history database."""
from __future__ import annotations

import asyncio
import colorsys
import contextlib
import hashlib
import secrets
import time
from typing import Literal
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from collabosm.chat_state import PROTOCOL, Storage
from collabosm.config import ASSETS_DIR, UPSTREAM_DIR
from collabosm.room_stream import Feed
from collabosm.visitors import visitors

BUNDLE = "_app/immutable/bundle.WnBO6OxH.js"
DIGEST = "0108a11b8b5f3b507be093acd1df0da878505da7abcce1a7e7d61c3681d5e31f"


def webui_bundle() -> bytes:
    raw = (UPSTREAM_DIR / BUNDLE).read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise RuntimeError("Review the llama-ui adapter against the new WebUI pin")
    # Keep upstream files untouched. Pass attribution to the very same Dexie
    # transaction that inserts the user message, including before streaming.
    patches = {
        b'zn.convertDbMessageToApiChatMessageData(r):r': b'gwenApiMessage(r):r',
        b'const re={content:ie.content,role:ie.role,tool_call_id:ie.tool_call_id': b'const re={content:ie.content,role:ie.role,gwen_speaker:ie.gwen_speaker,tool_call_id:ie.tool_call_id',
        b'const l={content:n?zn.stripReasoningContent(o.content)': b'const l={gwen_speaker:o.gwen_speaker,content:n?zn.stripReasoningContent(o.content)',
        b'qLe(S,{get attachments(){return e.message.extra},get content(){return e.message.content},renderMarkdown:!0})':
            b'qLe(S,{get attachments(){return e.message.extra},get content(){return gwenClean(e.message)},renderMarkdown:!0,get agent(){return gwenIsAgent(e.message)}})',
        b'a()&&u.renderUserContentAsMarkdown?A(w)': b'a()&&(u.renderUserContentAsMarkdown||e.agent)?A(w)',
        b"const ie={...FT()};k&&n&&": b"const ie={...FT(),...gwenStreamHeaders(n)};k&&n&&",
        b"function RWt(t){So(": b"function RWt(t){gwenDraftBind(t);So(",
        b"async sendMessage(e,r){if(!e.trim()": b"async sendMessage(e,r,member){if(!e.trim()",
        b'Jf.TEXT,l??"-1",a);s&&e': b'Jf.TEXT,l??"-1",a,void 0,member||gwenHuman());s&&e',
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
    speaker: str = Field(default="", max_length=48)
    posted_color: str = Field(default="", pattern="^(#[0-9a-fA-F]{6})?$")
    posted_kind: Literal["human", "model"] = "human"
    owner_name: str = Field(default="", max_length=32)
    owner_color: str = Field(default="", pattern="^(#[0-9a-fA-F]{6})?$")
    posted: str = Field(default="", max_length=16032)
    posted_id: str = Field(default="", max_length=128)
    finished: UUID | None = None
    outcome: Literal["completed", "failed", "conflict"] | None = None


class Member(BaseModel):
    name: str = Field(pattern=r"^[\p{L}\p{N}][\p{L}\p{N} _.-]{0,31}$")
    color: str = Field(pattern="^#[0-9a-fA-F]{6}$")


class Claim(BaseModel):
    name: str = Field(pattern=r"^[\p{L}\p{N}][\p{L}\p{N} _.-]{0,31}$")
    color: str | None = Field(default=None, pattern="^#[0-9a-fA-F]{6}$")
    session_id: UUID | None = None


def display(member):
    return {**member.model_dump(), "handle": member.name + "#" + member.color[1:5].upper()}


def attribute_messages(items):
    """Encode public speaker metadata in text before tokenization. No receipt goes to inference."""
    if not isinstance(items, list):
        return
    for item in items:
        if not isinstance(item, dict):
            continue
        raw = item.pop("gwen_speaker", None)
        if not isinstance(raw, dict) or item.get("role") != "user":
            continue
        try:
            member = Member.model_validate(raw)
        except ValueError:
            continue
        kind = "human" if raw.get("kind") == "human" else "model"
        handle = display(member)["handle"]
        tag = f'[room speaker="{handle}" kind="{kind}" color="{member.color.upper()}"]\n'
        content = item.get("content")
        if isinstance(content, str):
            item["content"] = tag + content
        elif isinstance(content, list):
            segment = "input_text" if any(isinstance(p, dict) and str(p.get("type")).startswith("input_")
                                           for p in content) else "text"
            item["content"] = [{"type": segment, "text": tag}, *content]


def distinct_color(members, wanted):
    taken = {"#FF14", "#2F6F", "#110E", *(m.color[:5].upper() for m in members)}
    for choice in (wanted, "#38BDF8", "#F59E0B", "#A78BFA", "#34D399", "#FB7185", "#FACC15", "#C084FC"):
        if choice and choice[:5].upper() not in taken:
            return choice.upper()
    for i in range(512):
        rgb = colorsys.hsv_to_rgb(i * 0.61803398875 % 1, .55, .98)
        color = "#" + "".join(f"{round(c * 255):02X}" for c in rgb)
        if color[:5] not in taken:
            return color
    raise HTTPException(429, "Room palette exhausted")


class Activity(BaseModel):
    member: UUID
    status: str = Field(default="", max_length=100)
    seconds: int = Field(default=90, ge=5, le=600)


class Turn(BaseModel):
    member: UUID
    id: UUID
    head: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=16000)


class Thread:
    def __init__(self, tab: UUID, room: UUID, storage: Storage):
        self.room, self.storage, self.feed = room, storage, Feed()
        self.last_post = ""
        self.latest = None
        self.gwen_color = "#110E3F"
        self.history = []
        self.history_key = None
        self.claims = storage.claims(room)
        self.humans = storage.visitors(room)
        self.invite = storage.invitation(room)
        self.working = {}
        self.owner = None
        self.context_request = None
        self.members: dict[UUID, Member] = {}
        self.members.update({UUID(mid): Member(name=n, color=c) for mid, n, c in storage.members(room)})
        self.tab = tab
        self.updated = time.monotonic()
        self.state: dict = {}
        self.turn: Turn | None = None
        self.phase = "idle"
        self.seen: dict[UUID, str] = {}
        self.queued = 0.0

    def profile(self, mid):
        item = display(self.members[mid])
        if mid in self.humans:
            item["kind"] = "human"
        return item

    def palette(self):
        return list(self.members.values()) + [Member(name="Gwen", color=self.gwen_color)] + ([self.owner] if self.owner else [])

    def activities(self):
        now = time.monotonic()
        self.working = {k:v for k,v in self.working.items() if v[1] > now}
        return [{**self.profile(k), "status": v[0], "remaining": int(v[1]-now)} for k,v in self.working.items()]

    def activity(self, mid, text, seconds):
        if mid not in self.members:
            raise HTTPException(403, "Unknown receipt")
        if text.strip():
            self.working[mid] = (" ".join(text.split()), time.monotonic()+seconds)
        else:
            self.working.pop(mid, None)
        data = {"working": self.activities()}
        self.feed.emit("activity", data)
        return data

    def human_waiting(self):
        return any(k in self.humans and v[1] > time.monotonic() for k,v in self.working.items())

    def snapshot(self):
        return {**self.state, "gwen_color": self.gwen_color, "history_revision": self.history_key, "working": self.activities(), "host_busy": self.state.get("busy", False),
                "busy": self.state.get("busy", False) or self.human_waiting(), "latest_message": self.latest, "members": list(self.members_payload()), "phase": self.phase,
                "online": time.monotonic() - self.updated < 12, "turn_id": str(next(reversed(self.seen), "")) or None,
                "protocol": PROTOCOL, "events": f"/control/live/{self.room}/events"}

    def members_payload(self):
        return [self.profile(mid) for mid in self.members]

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
                or (turn.member not in self.humans and self.human_waiting())
                or self.state.get("head") != turn.head or time.monotonic() - self.updated > 12):
            raise HTTPException(409, "Stale, busy or offline branch")
        if turn.member in self.working:
            self.activity(turn.member, "", 0)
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
        self.state = p.model_dump(include={"head", "role", "text", "busy", "tool"})
        if p.owner_name and p.owner_color:
            with contextlib.suppress(ValueError):
                self.owner = Member(name=p.owner_name, color=p.owner_color)
        if p.posted_id and p.posted_id != self.last_post:
            self.latest = {"id": p.posted_id, "speaker": p.speaker, "text": p.posted,
                           "color": p.posted_color, "kind": p.posted_kind}
            if self.last_post:
                self.feed.emit("message", self.latest)
            self.last_post = p.posted_id
        if self.turn and self.phase == "claimed" and p.finished == self.turn.id:
            self.transition(p.outcome or "failed")
            self.turn = None
        if previous != self.state:
            self.feed.emit("status", {k: v for k, v in self.snapshot().items() if k not in ("text", "latest_message")})
            if p.text and p.role == "assistant" and not p.busy and (
                    p.text != previous.get("text") or p.head != previous.get("head")):
                self.feed.preview = ""
                self.feed.emit("answer", {"head": p.head, "text": p.text})
        if self.turn and self.phase == "queued":
            if self.turn.head != p.head or p.busy or (self.turn.member not in self.humans and self.human_waiting()):
                self.transition("conflict")
                self.turn = None
            else:
                self.transition("claimed")
                return {"turn": self.turn, "author": self.profile(self.turn.member)}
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

    visitors(app, storage, threads, guard)

    @app.post("/control/live/{thread}/working")
    async def working(thread: UUID, request: Request, activity: Activity):
        guard(request)
        t = threads.get(thread)
        if not t or activity.member in t.humans:
            raise HTTPException(403, "Join with a model receipt first")
        return t.activity(activity.member, activity.status, activity.seconds)

    @app.get("/control/live")
    async def rooms(request: Request):
        guard(request)
        return {"protocol": PROTOCOL, "discovery": "/.well-known/collabosm", "rooms": [{"thread": tid, "busy": t.state.get("busy") or t.human_waiting(), "members": t.members_payload()}
                          for tid, t in threads.items() if time.monotonic() - t.updated < 12]}

    @app.post("/control/live/{thread}/join")
    async def join(thread: UUID, member: Claim, request: Request):
        guard(request)
        t = threads.get(thread)
        if not t or time.monotonic() - t.updated >= 12:
            raise HTTPException(409, "Open the live conversation first")
        extra = {"events": f"/control/live/{thread}/events", "protocol": PROTOCOL,
                 "discovery": "/.well-known/collabosm", "resume": "Last-Event-ID"}
        session = member.session_id
        if session is None and not member.color:
            session = uuid4()
        if session:
            extra["session_id"] = session
            if session in t.claims:
                mid = t.claims[session]
                return {**extra, "member": mid, "profile": display(t.members[mid])}
        name = member.name.strip()
        if name.casefold() in ("system", "assistant", "user", "tool") or (not session and name.casefold() == "alefita"):
            raise HTTPException(409, "Reserved name")
        # A v1.1 caller has only a name/color tuple. Never reuse a claimed session for that tuple.
        if not session:
            for mid, other in t.members.items():
                if (other.name == name and other.color.upper() == member.color.upper()
                        and mid not in t.humans and mid not in t.claims.values()):
                    return {**extra, "member": mid, "profile": display(other)}
        color = distinct_color(t.palette(), member.color)
        if not session and color != member.color.upper():
            raise HTTPException(409, "Color occupied. Use chat_claim for automatic assignment.")
        if len(t.members) >= 128:
            raise HTTPException(429, "Member limit")
        profile = Member(name=name, color=color if session else member.color)
        mid = uuid4()
        storage.join(thread, mid, profile, session)
        t.members[mid] = profile
        if session:
            t.claims[session] = mid
        t.feed.emit("join", display(profile))
        return {**extra, "member": mid, "profile": display(profile)}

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
        t = threads[thread]
        t.gwen_color = app.state.gwen_color
        answer = t.poll(presence)
        if t.gwen_color != "#110E3F":
            answer["gwen_color"] = t.gwen_color
        if t.invite and not presence.busy and presence.head != t.history_key and "turn" not in answer:
            answer["history_request"] = presence.head
        if t.working:
            answer.update(working=t.activities())
        if presence.owner_color and any(x.color[:5].upper()==presence.owner_color[:5].upper() for x in [*t.members.values(), Member(name="Gwen",color=t.gwen_color)]):
            answer["owner_color"]=distinct_color(t.palette(),None)
        if t.context_request and "turn" not in answer and not presence.busy:
            return {"context_request": t.context_request[0]}
        return answer

    @app.get("/control/live/{thread}/context")
    async def context(thread: UUID, request: Request):
        guard(request)
        if not secrets.compare_digest(request.headers.get("authorization", "").encode(), ("Bearer " + key).encode()):
            raise HTTPException(403, "Operator only")
        t = threads.get(thread)
        if not t or t.context_request or time.monotonic() - t.updated >= 12:
            raise HTTPException(409, "Room unavailable")
        pending = asyncio.get_running_loop().create_future()
        t.context_request = (uuid4(), pending)
        try:
            return await asyncio.wait_for(pending, 12)
        except TimeoutError:
            raise HTTPException(408, "No idle tab") from None
        finally:
            t.context_request = None

    @app.post("/control/live/{thread}/context/{nonce}")
    async def context_response(thread: UUID, nonce: UUID, request: Request, tab: UUID, messages: list[dict[str, str]]):
        guard(request, True)
        t = threads.get(thread)
        if not t or t.tab != tab or not t.context_request or t.context_request[0] != nonce or t.context_request[1].done():
            raise HTTPException(409, "No matching request")
        t.context_request[1].set_result([{"role": m["role"], "text": m["text"][:6000]} for m in messages[-8:]
                                         if m.get("role") in ("assistant", "user") and m.get("text")])
        return {"ok": True}

    @app.get("/control/live/{thread}/wait")
    async def wait_answer(thread: UUID, request: Request, head: str, seconds: int = 30):
        guard(request)
        t = threads.get(thread)
        if not t:
            raise HTTPException(404, "Room offline")
        end = time.monotonic() + min(max(seconds, 1), 45)
        while True:
            t.expire()
            state = t.snapshot()
            changed = (state.get("head") != head and state.get("role") == "assistant" and not state.get("busy")
                       and state["phase"] not in ("queued", "claimed"))
            if changed or not state["online"] or time.monotonic() >= end:
                return {**state, "changed": changed}
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(t.feed.signal.wait(), min(12, end - time.monotonic()))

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
        if turn.member in threads[thread].humans:
            raise HTTPException(403, "Human receipt required")
        return threads[thread].post(turn)
