import json
from uuid import uuid4

from fastapi.testclient import TestClient

from collabosm.server import create_app


def test_live_turn(make_control):
    cp = make_control()
    with TestClient(create_app(cp)) as c:
        live = f"/control/live/{uuid4()}"
        auth = {"Authorization": "Bearer " + cp.local_key}
        turn = dict(id=str(uuid4()), head="h", text="Astra here")
        state = dict(tab=str(uuid4()), head="h", role="assistant", text="Gwen", busy=False)
        assert c.post(live + "/poll", json=state).status_code == 401
        assert "collabosm-live.js" in c.get("/?embed=1").text
        assert b"An.sendMessage(" in c.get("/_app/immutable/collabosm-live.js").content
        assert c.post(live + "/poll", json=state).json() == {}
        assert c.get(live).status_code == 401
        assert c.get(live, headers=auth).json()["text"] == "Gwen"
        profile = {"name": "Astra", "color": "#a78bfa"}
        join = c.post(live + "/join", json=profile, headers=auth)
        assert join.status_code == 200
        turn["member"] = join.json()["member"]
        for bad in (dict(name="Alefita", color="#abcdef"), dict(name="Bob", color="#a78bfa")):
            assert c.post(live + "/join", json=bad, headers=auth).status_code == 409
        assert c.post(live + "/turns", json=turn).status_code == 401
        assert c.post(live + "/turns", json={**turn, "head": "old"}, headers=auth).status_code == 409
        assert c.post(live + "/turns", json=turn, headers=auth).status_code == 202
        assert c.post(live + "/turns", json=turn, headers=auth).json()["duplicate"]
        assert c.post(live + "/poll", json={**state, "tab": str(uuid4())}).status_code == 409
        assert c.post(live + "/poll", json=state).json() == {"turn": turn, "author": {**profile, "handle": "Astra#A78B"}}
        assert c.post(live + "/poll", json=state).json() == {}
        state.update(finished=turn["id"], outcome="completed", head="new", text="Hello")
        assert c.post(live + "/poll", json=state).json() == {}
        assert c.get(live, headers=auth).json()["phase"] == "completed"
        assert c.post(live + "/turns", json={**turn, "id": str(uuid4())}, headers=auth).status_code == 409


def test_research_tools(make_control):
    cp = make_control()
    with TestClient(create_app(cp), base_url="http://127.0.0.1:3020") as c:
        path = "/control/gwen/mcp"
        headers = {"Accept": "application/json, text/event-stream"}
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
        assert c.post(path, json=body, headers=headers).status_code == 401
        assert c.get("/control/gwen/legacy/sse").status_code == 401
        c.get("/?embed=1")
        for auth in ({"Authorization": "Bearer " + cp.local_key}, {"Sec-Fetch-Site": "same-origin"}):
            response = c.post(path, json=body, headers={**headers, **auth})
            assert response.status_code == 200, response.text
            data = next(line[6:] for line in response.text.splitlines() if line.startswith("data: "))
            assert {t["name"] for t in json.loads(data)["result"]["tools"]} == {
                "vm_diagnostic", "inspect_weight", "memory_search", "memory_read", "memory_add",
                "identity_read", "identity_propose", "svg_preview", "gwen_color"}
            assert cp.local_key not in response.text
