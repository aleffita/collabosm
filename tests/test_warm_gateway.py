"""A request can wait for prefill, decode or tools while other requests progress."""

import asyncio

import httpx
from fastapi.testclient import TestClient

from collabosm.server import _sse_with_heartbeat, create_app


class Pauses(httpx.AsyncByteStream):
    def __init__(self, *, fail=False):
        self.fail = fail
        self.closed = False

    async def __aiter__(self):
        yield b"event: output\ndata: first\n"
        await asyncio.sleep(0.025)
        yield b"data: second\n\n"
        await asyncio.sleep(0.025)
        if self.fail:
            raise httpx.RemoteProtocolError("fixture connection lost")
        yield b"data: [DONE]\n\n"

    async def aclose(self):
        self.closed = True


def test_pooled_gateway_keeps_event_boundaries_and_never_replays(make_control, monkeypatch):
    cp = make_control()
    cp.state.update(stage="ready", endpoint={"base": "http://127.0.0.1:8080/v1", "key": "test"})
    calls = []
    clients = []
    streams = [Pauses(), Pauses(fail=True)]
    http_client = httpx.AsyncClient

    def backend(req):
        assert "cookie" not in req.headers
        calls.append(req)
        return httpx.Response(
            200, headers={"Content-Type": "text/event-stream", "set-cookie": "backend=1"},
            stream=streams[len(calls) - 1],
        )

    def new_client(**kw):
        clients.append(http_client(transport=httpx.MockTransport(backend), **kw))
        return clients[-1]

    monkeypatch.setattr("collabosm.server.httpx.AsyncClient", new_client)
    monkeypatch.setattr("collabosm.server.SSE_PREFILL_KEEPALIVE_S", 0.003)
    monkeypatch.setattr(cp, "status", lambda: (_ for _ in ()).throw(AssertionError("hot path called status()")))
    with TestClient(create_app(cp)) as c:
        for i, path in enumerate(("chat/completions", "responses")):
            r = c.post(f"/v1/{path}", json={"stream": True}, headers={"Authorization": f"Bearer {cp.local_key}"})
            assert "set-cookie" not in r.headers
            assert r.content.startswith(b": waiting for inference\n\n")
            event = b"event: output\ndata: first\ndata: second\n\n"
            assert r.content.count(event) == 1
            assert b": waiting for inference\n\n" in r.content.split(event)[1]
            if i:
                assert b"upstream_stream_error" in r.content and b"[DONE]" not in r.content
            else:
                assert r.content.endswith(b"data: [DONE]\n\n")
            assert streams[i].closed and cp.active_requests == 0
        assert not clients[0].is_closed
    assert len(calls) == 2 and len(clients) == 1 and clients[0].is_closed


def test_cancelled_heartbeat_releases_pending_reader(monkeypatch):
    async def run():
        released = asyncio.Event()

        class Stalled(httpx.AsyncByteStream):
            async def __aiter__(self):
                try:
                    yield b"data: unfinished\n"
                    await asyncio.Event().wait()
                finally:
                    released.set()

        response = httpx.Response(200, stream=Stalled())
        source = _sse_with_heartbeat(response, None)
        assert (await anext(source)).startswith(b":")
        await source.aclose()
        await asyncio.wait_for(released.wait(), timeout=1)
        await response.aclose()
    monkeypatch.setattr("collabosm.server.SSE_PREFILL_KEEPALIVE_S", 0.01)
    asyncio.run(run())


def test_partial_event_is_not_delivered_as_success():
    async def run():
        response = httpx.Response(200, content=b'data: {"incomplete":true}\n')
        frames = [block async for block in _sse_with_heartbeat(response, None)]
        assert len(frames) == 1
        assert b"upstream_stream_error" in frames[0] and b"incomplete" not in frames[0]
    asyncio.run(run())
