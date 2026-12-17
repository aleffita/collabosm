import json
from uuid import uuid4

from fastapi.testclient import TestClient

from collabosm.live_chat import attribute_messages
from collabosm.server import create_app


def test_human_receipts_and_activity(make_control):
    cp = make_control()
    room = str(uuid4())
    live = f"/control/live/{room}"
    guest = f"/guest/{room}"
    op = {"Authorization": "Bearer " + cp.local_key}
    page = {"Sec-Fetch-Site": "same-origin"}
    data = dict(tab=str(uuid4()), head="a", role="assistant", text="hello", busy=False)
    with TestClient(create_app(cp)) as c:
        assert "Gwen · Painel" in c.get("/").text
        assert c.get("/guest").status_code == 200
        c.post(live + "/poll", json=data)
        assert c.post(live + "/invite", json={}, headers=op).status_code == 403
        invitation = c.post(live + "/invite", json={}, headers=page).json()["path"].split("/")[-1]
        assert c.post(guest + "/join", json={"name": "Bia", "color": "#112233"}).status_code == 401

        def enter():
            return c.post(
                guest + "/join",
                json={"name": "Bia", "color": "#112233"},
                headers={"Authorization": "Bearer " + invitation},
            ).json()

        one, two = enter(), enter()
        assert one["profile"]["handle"] != two["profile"]["handle"]
        assert one["profile"]["kind"] == "human"
        human = {"Authorization": "Bearer " + one["receipt"]}
        assert c.get(live, headers=human).status_code == 401
        model = c.post(live + "/join", headers=op, json={"name": "Bia", "session_id": str(uuid4())}).json()
        member = model["member"]
        r = c.post(live + "/working", headers=op, json={"member": member, "status": "Reading", "seconds": 20})
        assert r.json()["working"][0]["status"] == "Reading"
        assert member not in json.dumps(c.get(live, headers=op).json())
        assert c.post(live + "/poll", json=data).json()["working"][0]["status"] == "Reading"
        c.post(guest + "/typing", headers=human, json={})
        turn = {"id": str(uuid4()), "text": "hey", "head": "a"}
        assert c.post(live + "/turns", json=dict(turn, member=member), headers=op).status_code == 409
        assert c.post(guest + "/send", json=turn, headers=human).status_code == 202
        claimed = c.post(live + "/poll", json=data).json()
        assert claimed["author"] == one["profile"]
        assert claimed["turn"]["text"] == "hey"
        assert c.post(live + "/invite?revoke=true", json={}, headers=page).status_code == 200
        assert c.post(guest + "/send", json=turn, headers=human).status_code == 401


def test_pre_tokenization_labels_keep_tools_and_image_intact():
    image = {"type": "image_url", "image_url": {"url": "data:,test"}}
    profile = {"kind": "model", "name": "Gwen", "color": "#38BDF8", "receipt": "private"}
    rows = [
        {"role": "user", "content": "Text", "gwen_speaker": profile},
        {"role": "user", "content": [image], "gwen_speaker": dict(profile, kind="human")},
        {"role": "tool", "content": "other", "gwen_speaker": profile},
    ]
    attribute_messages(rows)
    attribute_messages(rows)
    assert rows[0]["content"] == '[room speaker="Gwen#38BD" kind="model" color="#38BDF8"]\nText'
    assert 'kind="human"' in rows[1]["content"][0]["text"]
    assert rows[1]["content"][1] == image
    assert rows[2] == {"role": "tool", "content": "other"}
    assert "private" not in json.dumps(rows)


def test_tunnel_isolated_and_watch_only(make_control, monkeypatch):
    app = create_app(make_control())
    room = str(uuid4())
    live = f"/control/live/{room}"
    guest = f"/guest/{room}"
    page = {"Sec-Fetch-Site": "same-origin"}
    data = dict(tab=str(uuid4()), head="a", role="assistant", text="hello", busy=False)
    tunnel = app.state.guest_tunnel

    async def opened(thread):
        tunnel.rooms.add(str(thread))
        return "https://first.trycloudflare.com"

    monkeypatch.setattr(tunnel, "open", opened)
    with TestClient(app) as c, TestClient(tunnel.app) as remote:
        c.get("/")
        c.post(live + "/poll", json=data)
        assert c.post(live + "/share", json={}).status_code == 403
        links = c.post(live + "/share", json={}, headers=page).json()
        spectator = {"Authorization": "Bearer " + links["watch"].split("/")[-2]}
        author = {"Authorization": "Bearer " + links["join"].split("/")[-2]}
        assert remote.get("/guest").status_code == 200
        for route in ("/", "/control/status", "/control/chat/mcp", "/v1/models", guest + "/events"):
            assert remote.get(route).status_code == 404
        assert remote.get(guest + "/sync").status_code == 401
        assert "hello" in remote.get(guest + "/sync", headers=spectator).text
        assert remote.get("/guest/assets/mark.svg").status_code == 200
        assert remote.get(guest + "/history").status_code == 401
        path = live + "/history?tab=" + data["tab"] + "&head=a"
        row = dict(id="a", speaker="Gwen", kind="model", color="#110E3F", text="**hello**")
        assert c.post(path, json=[row]).status_code == 200
        assert remote.get(guest + "/history", headers=spectator).json()["messages"] == [row]
        person = {"name": "Bia", "color": "#112233"}
        assert remote.post(guest + "/join", headers=spectator, json=person).status_code == 401
        assert (
            remote.post(
                guest + "/send", headers=spectator, json=dict(id=str(uuid4()), head="a", text="fake")
            ).status_code
            == 401
        )
        joined = remote.post(guest + "/join", headers=author, json=person).json()
        participant = {"Authorization": "Bearer " + joined["receipt"]}
        assert "Bia" in remote.get(guest + "/sync", headers=participant).text
        assert c.post(live + "/invite?revoke=true", json={}, headers=page).status_code == 200
        assert remote.get(guest + "/sync", headers=spectator).status_code == 404
        assert c.get(guest + "/sync", headers=spectator).status_code == 401
