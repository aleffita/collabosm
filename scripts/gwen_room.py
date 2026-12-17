"""Native HTTP/SSE room client for local agents. No WSL process or GPU allocation."""
from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from uuid import UUID, uuid4

BASE = "http://127.0.0.1:3020"


class LocalOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise RuntimeError("Unexpected redirect from local chat")


def headers():
    key = os.getenv("COLLABOSM_CHAT_KEY")
    if key:
        return {"Authorization": "Bearer " + key}
    keyfile = os.getenv("COLLABOSM_CHAT_KEY_FILE")
    if keyfile:
        return {"Authorization": "Bearer " + Path(keyfile).read_text(encoding="utf8").strip()}
    conf = Path.home() / ".gemini/config/mcp_config.json"
    config = json.loads(conf.read_text(encoding="utf-8-sig"))
    entry = config["mcpServers"]["collabosm-chat"]
    if entry["serverUrl"] != BASE + "/control/chat/mcp":
        raise RuntimeError("Check the local chat MCP configuration")
    return {"Authorization": entry["headers"]["Authorization"]}


def connect(path, data=None, last=None):
    auth = headers()
    if last:
        auth["Last-Event-ID"] = last
    auth["Accept"] = "text/event-stream" if path.endswith("/events") else "application/json"
    auth["Content-Type"] = "application/json"
    body = json.dumps(data).encode() if data is not None else None
    request = urllib.request.Request(BASE + path, data=body, headers=auth)
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), LocalOnly).open(request, timeout=35)


def call(path, data=None):
    with connect(path, data) as response:
        return json.load(response)


def events(stream):
    kind, seq, lines = "message", "", []
    for raw in stream:
        line = raw.decode("utf8").rstrip("\r\n")
        if not line:
            if lines:
                yield seq, kind, json.loads("\n".join(lines))
            kind, seq, lines = "message", "", []
            continue
        field, _, value = line.partition(":")
        if field == "id":
            seq = value.lstrip()
        if field == "event":
            kind = value.lstrip()
        if field == "data":
            lines.append(value.lstrip())


def discover():
    protocol = call("/.well-known/collabosm")
    if protocol["min_client_major"] > 1:
        raise SystemExit("Client update required. Rediscover tools with the local MCP server.")
    return protocol


def watch(thread, last, once, compact):
    delay = 1
    while True:
        try:
            protocol = discover()
            path = protocol["events"].replace("{thread}", str(thread))
            if not path.startswith("/control/live/") or not path.endswith("/events"):
                raise SystemExit("Unsupported room stream endpoint. Update the client.")
            with connect(path, last=last) as stream:
                for seq, kind, payload in events(stream):
                    delay = 1
                    if seq:
                        last = seq
                    if not (compact and kind == "delta"):
                        print(json.dumps(dict(id=seq, event=kind, data=payload), ensure_ascii=False), flush=True)
                    if once and kind == "answer":
                        return
        except urllib.error.HTTPError as exc:
            if exc.code not in (404, 502, 503, 504):
                raise
        except (OSError, EOFError, http.client.IncompleteRead):
            pass
        time.sleep(delay)
        delay = min(delay * 2, 15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("list")
    commands.add_parser("protocol")
    for action in ("claim", "join", "read", "watch", "send", "receipt"):
        cmd = commands.add_parser(action)
        cmd.add_argument("thread", type=UUID)
        if action == "claim":
            cmd.add_argument("name")
            cmd.add_argument("--session", type=UUID)
            cmd.add_argument("--color")
        if action == "join":
            cmd.add_argument("name")
            cmd.add_argument("color")
        if action == "watch":
            cmd.add_argument("--last")
            cmd.add_argument("--once", action="store_true", help="Stop after the next final answer")
            cmd.add_argument("--compact", action="store_true", help="Skip token deltas")
        if action == "send":
            cmd.add_argument("member", type=UUID)
            cmd.add_argument("head")
            cmd.add_argument("turn_id", type=UUID)
            cmd.add_argument("message")
        if action == "receipt":
            cmd.add_argument("turn_id", type=UUID)
    args = parser.parse_args()
    if args.action == "watch":
        return watch(args.thread, args.last, args.once, args.compact)
    protocol = discover()
    if args.action == "protocol":
        return protocol
    base = "/control/live"
    if args.action == "list":
        return call(base)
    path = base + "/" + str(args.thread)
    if args.action == "claim":
        ident = args.session or uuid4()
        print(f"Resume with --session {ident}", file=sys.stderr, flush=True)
        return call(path + "/join", dict(name=args.name, color=args.color, session_id=str(ident)))
    if args.action == "join":
        return call(path + "/join", dict(name=args.name, color=args.color))
    if args.action == "send":
        text = sys.stdin.read().strip() if args.message == "-" else args.message
        return call(path + "/turns", dict(member=str(args.member), head=args.head, id=str(args.turn_id), text=text))
    if args.action == "receipt":
        return call(path + "/receipts/" + str(args.turn_id))
    return call(path)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    try:
        result = main()
        if result is not None:
            print(json.dumps(result, ensure_ascii=False))
    except urllib.error.HTTPError as ex:
        raise SystemExit(f"HTTP {ex.code}. Reconnect or read the room before retrying.") from None
    except (OSError, http.client.IncompleteRead) as ex:
        raise SystemExit(f"{type(ex).__name__}. Check the receipt before retrying the same turn ID.") from None
