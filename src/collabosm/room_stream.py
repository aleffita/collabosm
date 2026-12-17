"""Room event stream. Never publish model reasoning, tool arguments or drafts."""
from __future__ import annotations

import asyncio
import json
import secrets
from collections import deque


class Feed:
    def __init__(self):
        self.epoch = secrets.token_hex(8)
        self.cursor = 0
        self.items = deque(maxlen=512)
        self.size = 0
        self.signal = asyncio.Event()
        self.preview = ""
        self.closed = False

    def emit(self, kind, data):
        self.cursor += 1
        encoded = json.dumps(data, separators=(",", ":"), ensure_ascii=True)
        event = f"id: {self.epoch}-{self.cursor}\nevent: {kind}\ndata: {encoded}\n\n"
        while self.items and (self.size + len(event) > 1_048_576 or len(self.items) == self.items.maxlen):
            self.size -= len(self.items.popleft()[1])
        self.items.append((self.cursor, event))
        self.size += len(event)
        self.signal.set()
        self.signal = asyncio.Event()

    def chunk(self, frame):
        for line in frame.splitlines():
            if not line.startswith(b"data:"):
                continue
            try:
                data = json.loads(line[5:])
                delta = data["choices"][0]["delta"]
                value = delta.get("content")
            except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                continue
            if isinstance(value, str) and value:
                self.preview = (self.preview + value)[-32000:]
                self.emit("delta", {"text": value})
            if delta.get("tool_calls"):
                for call in delta["tool_calls"]:
                    if isinstance(call, dict) and isinstance(call.get("function"), dict):
                        name = call["function"].get("name")
                        if isinstance(name, str) and name:
                            self.emit("tool", {"name": name[:128]})

    async def subscribe(self, last, snapshot):
        epoch, _, number = (last or "").partition("-")
        seen = int(number) if epoch == self.epoch and number.isdecimal() and len(number) < 19 else -1
        yield "retry: 2000\n\n"
        while not self.closed:
            signal = self.signal
            earliest = self.items[0][0] if self.items else self.cursor + 1
            if seen < earliest - 1 or seen > self.cursor:
                seen = self.cursor
                data = json.dumps(dict(snapshot(), partial=self.preview), ensure_ascii=True)
                yield f"id: {self.epoch}-{seen}\nevent: snapshot\ndata: {data}\n\n"
                continue
            if seen < self.cursor:
                for seq, event in list(self.items):
                    if seq > seen:
                        seen = seq
                        yield event
                continue
            try:
                await asyncio.wait_for(signal.wait(), timeout=10)
            except TimeoutError:
                yield ": keepalive\n\n"
        yield "event: offline\ndata: {}\n\n"
