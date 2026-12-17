"""One MCP call via the local chat-only server. Run in Debian under the serving user."""
import argparse
import json
import sys
import urllib.request
from pathlib import Path
from uuid import UUID

BASE = "http://127.0.0.1:3021/mcp"


class LocalOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise RuntimeError("Unexpected MCP redirect")


def rpc(method, params, ident=None):
    key = (Path.home() / ".config/collabosm/local-key").read_text().strip()
    msg = {"jsonrpc": "2.0", "method": method, "params": params}
    if ident is not None:
        msg["id"] = ident
    request = urllib.request.Request(BASE, json.dumps(msg).encode(), headers={
        "Authorization": "Bearer " + key, "Content-Type": "application/json",
        "MCP-Protocol-Version": "2025-11-25", "Accept": "application/json, text/event-stream",
    })
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}), LocalOnly)
    with client.open(request, timeout=25) as response:
        if ident is None:
            return
        data = json.load(response)
        if data.get("id") != ident or "result" not in data:
            raise RuntimeError("MCP request failed")
        return data["result"]


def main():
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("list")
    for action in ("read", "join", "send"):
        cmd = actions.add_parser(action)
        cmd.add_argument("thread", type=lambda value: str(UUID(value)))
        if action == "join":
            cmd.add_argument("name")
            cmd.add_argument("color")
        if action == "send":
            cmd.add_argument("member")
            cmd.add_argument("head")
            cmd.add_argument("turn_id")
            cmd.add_argument("text", help="Use - to read a message from stdin.")
    args = vars(parser.parse_args())
    tool = "chat_" + args.pop("action")
    if args.get("text") == "-":
        args["text"] = sys.stdin.read().strip()
    version = "2025-11-25"
    hello = rpc("initialize", {"protocolVersion": version, "capabilities": {},
                               "clientInfo": {"name": "gwen-chat", "version": "1"}}, 1)
    if hello.get("protocolVersion") != version or hello["serverInfo"]["name"] != "collabosm-chat":
        raise RuntimeError("Expected the chat-only MCP server")
    rpc("notifications/initialized", {})
    result = rpc("tools/call", {"name": tool, "arguments": args}, 2)
    if result.get("isError"):
        raise SystemExit(result["content"][0]["text"])
    print(json.dumps(result["structuredContent"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
