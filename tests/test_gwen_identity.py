import hashlib
import hmac
from uuid import uuid4

from fastapi.testclient import TestClient

from collabosm.gwen_identity import Notebook, apply_identity
from collabosm.server import create_app


def test_markdown_memory_and_identity_revision(tmp_path):
    book = Notebook(tmp_path)
    old = book.identity()
    one = book.add("Atenção", "Dois blocos", "test")
    assert book.add("Atenção", "Dois blocos", "test") == one
    book.add("Test", "Um bloco", "test")
    reopened = Notebook(tmp_path)
    assert reopened.search('atencao " OR *', 5)["matches"][0]["id"] == one["id"]
    assert "Dois blocos" in reopened.read(one["id"])["markdown"]
    assert reopened.search("unknown", 3) == {"matches": []}
    assert reopened.identity() == old


def test_approval_is_browser_only_and_stale_proposals_cannot_win(make_control):
    cp = make_control()
    book = Notebook()
    rev = book.identity()["revision"]
    for text in ("A", "B"):
        book.propose(rev, "Changed", text)
    b, a = book.pending()
    path = "/control/identity"
    auth = {"Authorization": "Bearer " + cp.local_key}
    web = {"Sec-Fetch-Site": "same-origin"}
    with TestClient(create_app(cp)) as c:
        assert c.get(path, headers=auth).status_code == 401
        c.get("/")
        assert c.get(path, headers=web).json()["revision"] == rev
        route = path + "/" + a["id"]
        assert c.post(route, headers=auth, json={"approve": True}).status_code == 401
        assert c.post(route, headers=web, json={"approve": True}).json()["identity"] == "A"
        assert c.post(path + "/" + b["id"], headers=web, json={"approve": True}).status_code == 409
        assert c.post(path + "/" + b["id"], headers=web, json={"approve": False}).status_code == 200
        assert book.identity()["identity"] == "A"
        assert book.pending() == []


def test_identity_separates_harness_from_user():
    user = {"role": "user", "content": "test"}
    dev = {"role": "developer", "content": [{"type": "input_text", "text": "tools"}]}
    for responses, key in ((True, "input"), (False, "messages")):
        body = {key: [dev, user]}
        if responses:
            body["instructions"] = "harness"
        for _ in range(2):
            apply_identity(body, responses, "Gwen")
        header = body["instructions"] if responses else body[key][0]["content"]
        assert header.startswith("Gwen\n\n[Developer") and header.endswith("tools")
        assert header.count("Gwen") == 1
        assert body[key][-1] == user
    body = {"input": "A"}
    apply_identity(body, True, "Gwen")
    assert body == {"instructions": "Gwen", "input": "A"}


def test_shared_names_and_stable_sessions(make_control):
    cp = make_control()
    path = "/control/live/" + str(uuid4())
    chat = hmac.digest(cp.local_key.encode(), b"collabosm/chat/v1", hashlib.sha256).hex()
    headers = {"Authorization": "Bearer " + chat}
    state = dict(tab=str(uuid4()), head="a", role="assistant", busy=False, text="Gwen",
                 posted_id="b", posted="Hello", speaker="Alefita")
    body = dict(name="Gwen", color="#2f6f6f", session_id=str(uuid4()))
    with TestClient(create_app(cp)) as c:
        c.get("/")
        c.post(path + "/poll", json=state)
        first = c.post(path + "/join", json=body, headers=headers).json()
        profiles = [first] + [c.post(path + "/join", json={**body,"session_id":str(uuid4())},
                                     headers=headers).json() for _ in range(5)]
        assert len({p["profile"]["handle"] for p in profiles}) == 6
        assert len({p["member"] for p in profiles}) == 6
        assert all(p["profile"]["handle"].startswith("Gwen#") and p["profile"]["color"] != "#2F6F6F"
                   for p in profiles)
        assert c.get(path + "/context", headers=headers).status_code == 403
        assert c.get("/control/gwen/mcp", headers=headers).status_code == 401
        c.cookies.clear()
        assert c.get("/v1/models", headers=headers).status_code == 401
        assert c.get(path + "/wait?head=previous", headers=headers).json()["changed"]
        assert c.get(path, headers=headers).json()["latest_message"]["text"] == "Hello"
    with TestClient(create_app(cp)) as c:
        c.get("/")
        c.post(path + "/poll", json=state)
        assert c.post(path + "/join", json=body, headers=headers).json() == first


def test_browser_notebook_and_manual_edit(make_control):
    cp = make_control()
    book = Notebook()
    first = book.identity()
    note = book.add("First note", "Markdown observation", "source A")
    base = "/control/identity"
    with TestClient(create_app(cp)) as c:
        assert c.post(base + "/notes", json={}).status_code == 401
        page = c.get("/")
        assert 'data-gwen-view="notes"' in page.text
        c.headers.update({"Sec-Fetch-Site": "same-origin"})
        assert c.post(base + "/notes", json={}).json()["total"] == 1
        hits = c.post(base + "/notes", json={"query":"observation"}).json()["matches"]
        assert hits[0]["id"] == note["id"]
        assert "source A" in c.get(base + "/notes/" + note["id"]).json()["markdown"]
        assert c.get(base + "/notes/unknown").status_code == 404
        assert c.get(base + "/history/unknown").status_code == 404
        assert c.post(base + "/edit", json={**first, "identity":" "}).status_code == 422
        body = {**first, "identity":"New identity"}
        saved = c.post(base + "/edit", json=body).json()
        assert saved["revision"] != first["revision"]
        assert c.post(base + "/edit", json=body).json() == saved
        assert c.post(base + "/edit", json={**first, "identity":"Other tab"}).status_code == 409
        history = c.get(base + "/history").json()
        assert len(history) == 1
        prior = c.get(base + "/history/" + history[0]["id"]).json()
        assert prior["identity"] == first["identity"]
        assert c.post(base + "/edit", json={**saved, **prior}).json() == first
