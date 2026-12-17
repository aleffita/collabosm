from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from collabosm.gwen_identity import Notebook
from collabosm.gwen_visual import preview
from collabosm.server import create_app


def test_scoped_history_humans_models_and_observers(make_control):
    cp = make_control()
    app = create_app(cp)
    thread = str(uuid4())
    host = f"/control/live/{thread}"
    guest = f"/guest/{thread}"
    state = dict(tab=str(uuid4()), head="start", role="assistant", busy=False, text="Hello")
    page = {"Sec-Fetch-Site": "same-origin"}
    op = {"Authorization": "Bearer " + cp.local_key}
    with TestClient(app) as c:
        c.get("/")
        assert c.get("/guest/assets/wordmark.svg").headers["content-type"].startswith("image/svg")
        assert c.get("/guest/assets/markdown-it.min.js").status_code == 200
        assert c.get("/guest/assets/private").status_code == 404

        def poll():
            return c.post(host + "/poll", json=state).json()

        assert "history_request" not in poll()
        key = c.post(host + "/invite", json={}, headers=page).json()["path"].split("/")[-1]
        users = [
            c.post(
                guest + "/join",
                headers={"Authorization": "Bearer " + key},
                json={"name": "Gwen", "color": "#012345"},
            ).json()
            for _ in range(3)
        ]
        agents = [
            c.post(
                host + "/join",
                headers=op,
                json={"name": "Gwen", "session_id": str(uuid4()), "color": "#012345"},
            ).json()
            for _ in range(3)
        ]
        assert len({a["profile"]["color"][:5] for a in users + agents}) == 6
        assert poll()["history_request"] == "start"
        rows = [
            dict(
                id=str(i), text="**Old** <think>private</think>", speaker="Bia", kind="human", color="#123abc"
            )
            for i in range(120)
        ]
        url = host + "/history?tab=" + state["tab"] + "&head="
        assert c.post(url + "stale", json=rows).status_code == 409
        assert c.post(url + "start", json=rows).json()["count"] == 120
        assert "history_request" not in poll()
        assert c.get(guest + "/history").status_code == 401
        for u in users:
            result = c.get(guest + "/history", headers={"Authorization": "Bearer " + u["receipt"]})
            assert len(result.json()["messages"]) == 120 and "private" not in result.text
        # Publish partial output on a simulated feed and check independent replay cursors.
        t = next(iter(app.state.chat_rooms.values()))
        cursor = f"{t.feed.epoch}-{t.feed.cursor}"
        for token in ["**Hello", " Gwen**"]:
            t.feed.chunk(('data: {"choices":[{"delta":{"content":"' + token + '"}}]}').encode())
        for user in users:
            headers = {"Authorization": "Bearer " + user["receipt"], "Last-Event-ID": cursor}
            batch = c.get(guest + "/sync", headers=headers)
            assert batch.text.count("event: delta") == 2
            assert "**Hello" in batch.text and "Gwen**" in batch.text
        for i, sender in enumerate(users + agents):
            human = i < 3
            auth = {"Authorization": "Bearer " + sender["receipt"]} if human else op
            turn = dict(id=str(uuid4()), head=state["head"], text="Hello")
            if not human:
                turn["member"] = sender["member"]
            path = guest + "/send" if human else host + "/turns"
            assert c.post(path, headers=auth, json=turn).status_code == 202
            assert c.post(path, headers=auth, json=turn).json()["duplicate"]
            assert poll()["author"] == sender["profile"]
            state.update(head=str(uuid4()), finished=turn["id"], outcome="completed")
            assert poll()["history_request"] == state["head"]
        c.post(host + "/invite?revoke=true", json={}, headers=page)
        assert (
            c.get(guest + "/history", headers={"Authorization": "Bearer " + users[0]["receipt"]}).status_code
            == 401
        )
        assert not app.state.chat_rooms[next(iter(app.state.chat_rooms))].history


def test_color_and_vector(tmp_path):
    book = Notebook(tmp_path)
    assert book.color("#673eff") == "#673EFF"
    assert Notebook(tmp_path).color() == "#673EFF"
    with pytest.raises(ValueError):
        book.color("not a color")
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128"><circle cx="64" cy="64" r="50"/></svg>'
    )
    assert preview(svg, 32)["png"].startswith("iVBOR")
    with pytest.raises(ValueError):
        preview(svg.replace("<circle", '<image href="file:///etc/hosts"/><circle'))
