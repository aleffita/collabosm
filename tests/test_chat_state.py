import asyncio
import json
from uuid import uuid4

from fastapi.testclient import TestClient

from collabosm.room_stream import Feed
from collabosm.server import create_app


def test_gateway_refresh_restores_browser_cookie_and_private_drafts(make_control):
    cp = make_control()
    room = str(uuid4())
    path = "/control/drafts/" + room
    headers = {"Sec-Fetch-Site": "same-origin"}
    with TestClient(create_app(cp)) as c:
        c.get("/")
        session = c.cookies.get("collabosm-session")
        profile = c.cookies.get("collabosm-drafts")
        assert session != cp.local_key
        assert c.get(path).status_code == 401
        body = {"version": 0, "payload": json.dumps({"message": "private", "files": [{"bytes": "abc"}]})}
        assert c.post(path, headers=headers, json=body).json() == {"version": 1}
        assert c.post(path, headers=headers, json=body).json() == {"version": 1}
        assert c.post(path, headers=headers, json={**body, "payload": "race"}).status_code == 409
        assert c.get("/.well-known/collabosm").json()["resume_header"] == "Last-Event-ID"
    with TestClient(create_app(cp)) as c:
        c.get("/")
        assert session == c.cookies.get("collabosm-session")
        assert c.get(path, headers=headers).json()["payload"] == ""
        c.cookies.clear()
        c.cookies.set("collabosm-drafts", profile)
        c.cookies.set("collabosm-session", "previous-controller", domain="testserver.local", path="/")
        embed = {"Referer": "http://127.0.0.1:3020/?embed=1"}
        assert c.get("/v1/models", headers=embed).status_code == 401
        assert "collabosm-session" not in c.get("/control/status", headers={"Sec-Fetch-Site": "cross-site"}).cookies
        r = c.get("/control/status", headers=headers)
        assert r.cookies.get("collabosm-session") == session
        assert c.get("/v1/models", headers=embed).status_code == 200
        assert "collabosm-session" not in c.get("/control/status", headers=headers).cookies
        assert c.get(path, headers=headers).json() == {**body, "version": 1}
        assert c.post(path, headers=headers, json={"version": 1, "payload": ""}).json()["version"] == 2
        assert c.get(path, headers=headers).json()["payload"] == ""


def test_reconnect_keeps_members_and_blocks_duplicates(make_control):
    cp = make_control()
    path = "/control/live/" + str(uuid4())
    headers = {"Authorization": "Bearer " + cp.local_key}
    state = dict(tab=str(uuid4()), head="A", role="assistant", text="reply", busy=False)
    with TestClient(create_app(cp)) as c:
        c.get("/")
        c.post(path + "/poll", json=state)
        member = c.post(path + "/join", json={"name":"Gemini","color":"#F59E0B"}, headers=headers).json()
        turn = dict(id=str(uuid4()), member=member["member"], head="A", text="test")
        assert c.post(path + "/turns", json=turn, headers=headers).status_code == 202
        assert c.post(path + "/poll", json=state).json()["turn"] == turn
        c.post(path + "/poll", json={**state,"head":"B","outcome":"completed","finished":turn["id"]})
        assert c.get(path + "/events").status_code == 401
    with TestClient(create_app(cp)) as c:
        c.get("/")
        c.post(path + "/poll", json={**state,"head":"B"})
        assert c.post(path + "/turns", json=turn, headers=headers).json()["duplicate"]
        assert c.get(path + "/receipts/" + turn["id"], headers=headers).json()["phase"] == "completed"
        assert not c.post(path + "/poll", json=state).json()


def test_replay_skips_private_data():
    async def check():
        feed = Feed()
        watch = feed.subscribe("", lambda: {"phase":"idle"})
        assert "retry" in await anext(watch)
        assert "snapshot" in await anext(watch)
        feed.chunk(b'data: {"choices":[{"delta":{"reasoning_content":"SECRET","content":"Gwen"}}]}\n\n')
        msg = await anext(watch)
        assert "Gwen" in msg and "SECRET" not in msg
        end = msg.splitlines()[0].removeprefix("id: ")
        await watch.aclose()
        feed.emit("status", {"busy": False})
        resumed = feed.subscribe(end, dict)
        await anext(resumed)
        assert "event: status" in await anext(resumed)
        await resumed.aclose()
        for step in range(520):
            feed.emit("delta", {"step": step})
        expired = feed.subscribe(end, dict)
        await anext(expired)
        assert "event: snapshot" in await anext(expired)
        await expired.aclose()
    asyncio.run(check())
