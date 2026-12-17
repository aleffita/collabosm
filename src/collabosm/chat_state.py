"""Private per-profile drafts and durable group chat receipts."""
from __future__ import annotations

import hashlib
import json
import re
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field

from collabosm.config import ASSETS_DIR

LIMIT = 96 * 1024 * 1024
COOKIE = "collabosm-drafts"
PROTOCOL = "1.3"


_revision_lock = threading.Lock()
_revision = ""
_next_check = 0.0


def _ui_revision():
    global _revision, _next_check
    # Avoid six cross-filesystem reads per status request per open tab on WSL.
    if time.monotonic() < _next_check or not _revision_lock.acquire(blocking=False):
        return _revision
    try:
        digest = hashlib.sha256(PROTOCOL.encode())
        for name in ("control.js", "control.css", "shell.html", "live-chat.js", "drafts.js"):
            digest.update((ASSETS_DIR / name).read_bytes())
        digest.update(Path(__file__).with_name("live_chat.py").read_bytes())
        _revision = digest.hexdigest()[:20]
    except OSError:
        # A transient file-share error must not sign out the UI or trigger a reload.
        pass
    finally:
        _next_check = time.monotonic() + 8
        _revision_lock.release()
    return _revision


def manifest():
    return {
        "version": PROTOCOL, "min_client_major": 1, "ui": _ui_revision(),
        "discovery": "/.well-known/collabosm", "mcp": "/control/chat/mcp",
        "sse": "/control/chat/legacy/sse", "transport": "streamable-http",
        "capabilities": ["participants", "chat_post", "chat_working", "chat_claim", "chat_wait", "room_sse", "resume_last_event_id", "drafts", "typing", "turn_receipts", "chat_join", "chat_read", "chat_send"],
        "events": "/control/live/{thread}/events",
        "events_auth": "Bearer", "resume_header": "Last-Event-ID", "rpc": "/control/live/{thread}/turns",
        "upgrade": {"compatible": "refresh_tools", "incompatible": "reconnect_and_discover",
                    "executable_required": False, "retry": "same_turn_id_and_payload_only"},
    }


def profile_cookie(request: Request, response: Response):
    if not re.fullmatch("[a-f0-9]{64}", request.cookies.get(COOKIE, "")):
        response.set_cookie(COOKIE, secrets.token_hex(32), httponly=True, samesite="strict",
                            max_age=365 * 86400)


class Draft(BaseModel):
    version: int = Field(ge=0)
    payload: str = Field(max_length=LIMIT)


class Storage:
    def __init__(self, root: Path):
        folder = root / "group-private"
        folder.mkdir(exist_ok=True, parents=True, mode=0o700)
        self.path = folder / "chat.sqlite3"
        with self.db() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS drafts(
                    owner TEXT, room TEXT, version INTEGER, digest TEXT, payload TEXT,
                    PRIMARY KEY(owner,room));
                CREATE TABLE IF NOT EXISTS receipts(
                    room TEXT, id TEXT, digest TEXT, state TEXT,
                    PRIMARY KEY(room,id));
                CREATE TABLE IF NOT EXISTS visitors(
                    room TEXT, member TEXT, PRIMARY KEY(room,member));
                CREATE TABLE IF NOT EXISTS invitations(room TEXT PRIMARY KEY, token TEXT);
                CREATE TABLE IF NOT EXISTS claims(
                    room TEXT, session TEXT, member TEXT, PRIMARY KEY(room,session), UNIQUE(room,member));
                CREATE TABLE IF NOT EXISTS profiles(
                    room TEXT, id TEXT, name TEXT, color TEXT, PRIMARY KEY(room,id));
            """)
        self.path.chmod(0o600)

    @contextmanager
    def db(self):
        conn = sqlite3.connect(self.path, timeout=5)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def read(self, owner, room):
        with self.db() as db:
            row = db.execute("SELECT version,payload FROM drafts WHERE owner=? AND room=?",
                             (owner, room)).fetchone()
        return dict(version=row[0], payload=row[1]) if row else dict(version=0, payload="")

    def write(self, owner, room, draft):
        digest = hashlib.sha256(draft.payload.encode()).hexdigest()
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT version,digest FROM drafts WHERE owner=? AND room=?",
                             (owner, room)).fetchone()
            if row and row[1] == digest:
                return {"version": row[0]}
            if draft.version != (row[0] if row else 0):
                raise HTTPException(409, "Newer draft in another tab")
            db.execute("INSERT OR REPLACE INTO drafts VALUES(?,?,?,?,?)",
                       (owner, room, draft.version + 1, digest, draft.payload))
        return {"version": draft.version + 1}

    def receipt(self, room, ident):
        with self.db() as db:
            return db.execute("SELECT digest,state FROM receipts WHERE room=? AND id=?",
                              (str(room), str(ident))).fetchone()

    def record(self, room, ident, digest, state):
        with self.db() as db:
            db.execute("INSERT OR REPLACE INTO receipts VALUES(?,?,?,?)",
                       (str(room), str(ident), digest, state))

    def members(self, room):
        with self.db() as db:
            return db.execute("SELECT id,name,color FROM profiles WHERE room=?", (str(room),)).fetchall()

    def claims(self, room):
        with self.db() as db:
            return {UUID(session): UUID(mid) for session, mid in db.execute(
                "SELECT session,member FROM claims WHERE room=?", (str(room),))}

    def visitors(self, room):
        with self.db() as db:
            return {UUID(row[0]) for row in db.execute("SELECT member FROM visitors WHERE room=?", (str(room),))}

    def invitation(self, room, action="get"):
        with self.db() as db:
            if action == "create":
                db.execute("INSERT OR IGNORE INTO invitations VALUES(?,?)", (str(room), secrets.token_urlsafe(32)))
            elif action == "revoke":
                db.execute("DELETE FROM invitations WHERE room=?", (str(room),))
            row = db.execute("SELECT token FROM invitations WHERE room=?", (str(room),)).fetchone()
            return row[0] if row else None

    def join(self, room, ident, member, session=None, *, human=False):
        with self.db() as db:
            db.execute("INSERT INTO profiles VALUES(?,?,?,?)",
                       (str(room), str(ident), member.name, member.color))
            if human:
                db.execute("INSERT INTO visitors VALUES(?,?)", (str(room), str(ident)))
            if session:
                db.execute("INSERT INTO claims VALUES(?,?,?)", (str(room), str(session), str(ident)))


def install_state(app: FastAPI, storage: Storage):
    def owner(request):
        cookie = request.cookies.get(COOKIE, "")
        if (request.headers.get("sec-fetch-site") != "same-origin" or
                not re.fullmatch("[a-f0-9]{64}", cookie)):
            raise HTTPException(401, "Browser profile required")
        return hashlib.sha256(cookie.encode()).hexdigest()

    @app.get("/.well-known/collabosm")
    def protocol(response: Response):
        response.headers["Cache-Control"] = "no-store"
        return manifest()

    @app.get("/control/drafts/{room}")
    def get_draft(room: str, request: Request, response: Response):
        response.headers["Cache-Control"] = "no-store"
        return storage.read(owner(request), _room(room))

    @app.post("/control/drafts/{room}")
    async def save_draft(room: str, request: Request):
        from starlette.concurrency import run_in_threadpool

        profile = owner(request)
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > LIMIT:
                raise HTTPException(413, "Draft exceeds 96 MiB")
            raw.extend(chunk)
        try:
            draft = Draft.model_validate(json.loads(raw))
        except ValueError:
            raise HTTPException(422, "Invalid draft") from None
        return await run_in_threadpool(storage.write, profile, _room(room), draft)


def _room(room):
    if room == "new":
        return room
    try:
        return str(UUID(room))
    except ValueError:
        raise HTTPException(404, "Invalid room") from None
