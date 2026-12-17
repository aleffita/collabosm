"""Tests for FastAPI routes, CSRF/DNS-rebinding guards, WebUI bridges, and SSE Meter."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from collabosm.server import Meter, create_app


def test_core_routes_and_webui_bridges(make_control) -> None:
    cp = make_control()
    called_quit = []
    app = create_app(cp, shutdown_fn=lambda: called_quit.append(True))
    client = TestClient(app)

    assert client.get("/healthz").json() == {"ok": True}

    st = client.get("/control/status")
    assert st.status_code == 200
    body = st.json()
    assert body["stage"] == "idle"
    assert "fake" not in body
    assert body["default_recipe"] in {row["id"] for row in body["recipes"]}
    assert {m["wizard_profile"] for m in body["models"] if m["wizard_profile"]} == {
        "orca-gguf", "orca-vllm", "orca-basalt",
    }

    # Shell and embedded WebUI both serve cleanly
    shell = client.get("/")
    assert shell.status_code == 200
    assert "Control Plane" in shell.text
    assert 'id="conversation"' in shell.text and 'class="chat-shell"' in shell.text

    embed = client.get("/?embed=1")
    assert embed.status_code == 200
    assert "<html" in embed.text.lower()

    # llama.cpp WebUI bridge endpoints never 404/503 when idle
    assert client.get("/tools").json() == []
    assert client.post("/tools", json={}).status_code == 200
    assert client.post("/tools", json={}).json() == []
    assert client.get("/props").json()["n_ctx"] == 614224
    assert client.get("/slots").json() == [{"id": 0, "is_processing": False}]

    # Idle /v1/models: 200 empty list for embedded iframe, 503 for external clients
    r_embed = client.get("/v1/models", headers={"Referer": "http://127.0.0.1:3020/?embed=1"})
    assert r_embed.status_code == 200
    assert r_embed.json() == {"object": "list", "data": []}

    r_ext = client.get("/v1/models")
    assert r_ext.status_code == 503

    # Confirmation gate via HTTP
    r_sel = client.post("/control/select", json={"recipe": "l4/qwen38-fn-orca", "overrides": {"context": 1048576}})
    assert r_sel.status_code == 200
    assert r_sel.json()["code"] == "confirm_required"
    assert client.post("/control/cancel", json={}).json()["code"] == "cancelled"

    # Quit endpoint answers before shutdown
    r_quit = client.post("/control/quit", json={})
    assert r_quit.status_code == 200
    assert r_quit.json()["code"] == "quitting"


def test_csrf_and_dns_rebinding_guards(make_control) -> None:
    cp = make_control()
    app = create_app(cp)
    client = TestClient(app)

    # DNS rebinding Host rejected
    r_host = client.get("/control/status", headers={"Host": "evil.example.com:3020"})
    assert r_host.status_code == 403

    # Non-JSON POST rejected with 415
    r_ctype = client.post("/control/cancel", content="{}", headers={"Content-Type": "text/plain"})
    assert r_ctype.status_code == 415

    # Cross-origin POST rejected with 403
    r_origin = client.post(
        "/control/cancel",
        json={},
        headers={"Origin": "http://evil.example.com"},
    )
    assert r_origin.status_code == 403

    # Cross-site Sec-Fetch-Site rejected with 403
    r_sfs = client.post("/control/cancel", json={}, headers={"Sec-Fetch-Site": "cross-site"})
    assert r_sfs.status_code == 403


def test_meter_parses_chat_and_responses_streams() -> None:
    m1 = Meter()
    m1.feed(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n')
    m1.feed(
        b'data: {"choices":[],"timings":{"prompt_n":100,"cache_n":50,"prompt_ms":100.0,'
        b'"predicted_n":20,"predicted_ms":200.0}}\n'
    )
    res1 = m1.result()
    assert res1 is not None
    assert res1["source"] == "server"
    assert res1["prefill"] == 1000.0
    assert res1["decode"] == 100.0
    assert res1["prompt_total"] == 150

    m2 = Meter()
    m2.feed(b'data: {"type":"response.output_text.delta","delta":"hello"}\n')
    m2.feed(b'data: {"type":"response.completed","response":{"usage":{"input_tokens":80,"output_tokens":10}}}\n')
    res2 = m2.result()
    assert res2 is not None
    assert res2["source"] == "proxy"
    assert res2["predicted_n"] == 10


def test_proxy_strips_content_encoding_on_gzip_upstream(make_control, monkeypatch) -> None:
    import gzip

    import httpx

    cp = make_control()
    cp.state["stage"] = "ready"
    cp.state["endpoint"] = {"base": "https://example.trycloudflare.com/v1", "key": "sk-test", "key_pending": False}

    raw_json = b'{"object":"list","data":[{"id":"qwen3.8-flash-next"}]}'
    gz_body = gzip.compress(raw_json)
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            headers={"Content-Type": "application/json", "Content-Encoding": "gzip"},
            content=gz_body,
        )
    )
    orig_async_client = httpx.AsyncClient

    class _PatchedClient(orig_async_client):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = transport
            super().__init__(*args, **kwargs)

    monkeypatch.setattr("collabosm.server.httpx.AsyncClient", _PatchedClient)
    client = TestClient(create_app(cp))
    resp = client.get("/v1/models", headers={"Authorization": "Bearer " + cp.local_key})
    assert resp.status_code == 200
    assert "content-encoding" not in {k.lower() for k in resp.headers}
    assert resp.json()["data"][0]["id"] == "qwen3.8-flash-next"


def test_sse_sends_keepalive_during_slow_prefill(make_control, monkeypatch) -> None:
    import asyncio

    import httpx

    cp = make_control()
    cp.state.update(stage="ready", endpoint={"base": "http://127.0.0.1:8080/v1", "key": "test"})
    event = b'data: {"choices":[{"delta":{"content":"ready"}}]}\n\n'

    class DelayedPrefill(httpx.AsyncByteStream):
        async def __aiter__(self):
            await asyncio.sleep(0.025)
            yield event
            yield b"data: [DONE]\n\n"

    transport = httpx.MockTransport(
        lambda _: httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, stream=DelayedPrefill(),
        )
    )
    async_client = httpx.AsyncClient
    monkeypatch.setattr("collabosm.server.SSE_PREFILL_KEEPALIVE_S", 0.005)
    monkeypatch.setattr(
        "collabosm.server.httpx.AsyncClient", lambda **kwargs: async_client(transport=transport, **kwargs),
    )
    with TestClient(create_app(cp)) as client:
        response = client.post(
            "/v1/chat/completions", json={"stream": True}, headers={"Authorization": f"Bearer {cp.local_key}"},
        )
    assert response.status_code == 200
    assert response.content.startswith(b": waiting for inference\n\n")
    assert response.content.endswith(event + b"data: [DONE]\n\n")


def test_models_payload_enrichment_for_qwen4(make_control) -> None:
    import json

    from collabosm.server import _enrich_models_payload

    cp = make_control()
    cp.state["selected"] = "a100-40g/qwen4-35b-a3b-orca-33g"
    raw = json.dumps(
        {
            "object": "list",
            "data": [
                {
                    "id": "qwen4-35b-a3b-abliterated-mix-33g",
                    "capabilities": ["completion"],
                    "meta": {"n_ctx": 1048576},
                }
            ],
        }
    ).encode("utf-8")
    out = json.loads(_enrich_models_payload(raw, cp).decode("utf-8"))
    item = out["data"][0]
    assert item["reasoning"] is True
    assert item["context_length"] == 1048576
    assert item["context_window"] == 1048576
    assert set(item["capabilities"]) >= {"completion", "tools", "reasoning", "vision"}
    assert "reasoning_effort" in item["supported_parameters"]
    assert item["architecture"]["input_modalities"] == ["text", "image"]
    assert item["input"] == ["text", "image"]
    assert out["data"][1] == {**item, "id": "Gwen", "name": "Gwen"}


def test_basalt_alias_reports_effective_window_vision_and_reasoning(make_control) -> None:
    import json

    from collabosm.server import _enrich_models_payload

    cp = make_control()
    cp.job_recipe = {
        "served_id": "Qwen4",
        "vision": True,
        "env": {"ENGINE": "basalt-qwen4", "BASALT_CONTEXT": "820000"},
    }
    upstream = [{"id": "Qwen4", "meta": {"n_ctx": 1048576}}]
    out = json.loads(_enrich_models_payload(json.dumps({"data": upstream, "models": upstream}).encode(), cp))
    for name in ("data", "models"):
        item, = out[name]
        assert item["id"] == "Gwen"
        assert item["context_length"] == item["context_window"] == 820000
        assert item["architecture"]["input_modalities"] == ["text", "image"]
        assert item["reasoningEfforts"] == {"off": "off", "low": "low", "high": "high", "xhigh": "xhigh"}


@pytest.mark.parametrize(("multimodal_limits", "expected_limit"), [
    ('{"image":{"count":8},"video":{"count":0}}', 8),
    ('{"video":0}', 999),
])
def test_qwen4_alias_serves_models_and_responses(make_control, monkeypatch, multimodal_limits, expected_limit) -> None:
    import json

    import httpx

    cp = make_control()
    cp.job_recipe = next(r for r in cp.recipes if r["id"] == "l4/qwen4-35b-a3b-orca-w4a16-vllm")
    model = cp.job_recipe["served_id"]
    cp.state.update(
        stage="ready",
        live_model=model,
        endpoint={"base": "http://127.0.0.1:8080/v1", "key": "test"},
        runtime_configuration={
            "ENGINE": "vllm",
            "VLLM_LIMIT_MM": multimodal_limits,
            "VLLM_CONTEXT": "1048576",
        },
    )
    request_body = {
        "model": "Qwen4",
        "input": [{"role": "user", "content": [
            {"type": "input_image", "image_url": "data:image/png;base64,AA=="},
            {"type": "input_image", "image_url": "data:image/png;base64,AQ=="},
        ]}],
        "reasoning": {"effort": "xhigh"},
    }

    def upstream(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": model, "capabilities": ["video"]}]})
        assert request.url.path == "/v1/responses"
        sent = json.loads(request.content)
        assert "Gwen" in sent.pop("instructions")
        assert sent == {**request_body, "model": model}
        return httpx.Response(200, json={"id": "resp-test", "model": model})

    transport = httpx.MockTransport(upstream)
    async_client = httpx.AsyncClient
    monkeypatch.setattr("collabosm.server.httpx.AsyncClient", lambda **kwargs: async_client(transport=transport, **kwargs))
    headers = {"Authorization": f"Bearer {cp.local_key}"}
    with TestClient(create_app(cp)) as client:
        for path in ("/v1/models", "/models"):
            response = client.get(path, headers=headers)
            assert response.status_code == 200
            canonical, alias = response.json()["data"]
            assert canonical["id"] == model
            assert alias["id"] == "Gwen"
            assert alias["context_window"] == 1048576
            assert alias["input"] == ["text", "image"]
            assert alias["max_images_per_prompt"] == canonical["max_images_per_prompt"] == expected_limit
            assert "video" not in alias["capabilities"]
            assert alias["reasoningEfforts"] == {"off": "none", "low": "low", "high": "high", "xhigh": "xhigh"}
        assert client.post("/v1/responses", headers=headers, json=request_body).status_code == 200


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/responses"])
@pytest.mark.parametrize("engine", ["basalt-qwen4", "vllm"])
def test_proxy_keeps_basalt_function_schema_keys_stable(make_control, monkeypatch, path, engine) -> None:
    import json

    import httpx

    cp = make_control()
    cp.state.update(
        stage="ready", live_model="Qwen4",
        endpoint={"base": "http://127.0.0.1:8080/v1", "key": "test"},
        runtime_configuration={"ENGINE": engine},
    )
    parameters = {"type": "object", "properties": {"z": {"type": "string"}, "a": {"type": "integer"}},
                  "required": ["z", "a"]}
    declaration = {"name": "read_reference", "parameters": parameters}
    schema = ({"type": "function", "function": declaration} if path.endswith("completions")
              else {"type": "function", **declaration})
    builtin = {"type": "web_search", "z": 1, "a": 2}
    payload = {"model": "Qwen4", "tools": [builtin, schema], "tool_choice": "auto"}

    def upstream(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body == payload
        assert list(body["tools"][0]) == list(builtin)
        forwarded = body["tools"][1].get("function", body["tools"][1])["parameters"]
        expected = ["a", "z"] if engine == "basalt-qwen4" else ["z", "a"]
        assert list(forwarded["properties"]) == expected
        assert forwarded["required"] == ["z", "a"]
        return httpx.Response(200, json={"model": "Qwen4"})

    transport = httpx.MockTransport(upstream)
    async_client = httpx.AsyncClient
    monkeypatch.setattr("collabosm.server.httpx.AsyncClient", lambda **kwargs: async_client(transport=transport, **kwargs))
    with TestClient(create_app(cp)) as client:
        response = client.post(path, headers={"Authorization": f"Bearer {cp.local_key}"}, json=payload)
        assert response.status_code == 200


def test_strata_and_exl3_models_enrichment_exposes_efforts_vision_and_context(make_control) -> None:
    import json

    from collabosm.server import _enrich_models_payload

    cp = make_control()
    cp.job_recipe = {
        "served_id": "Qwen3.5-35B-A3B",
        "vision": True,
        "env": {"ENGINE": "strata-orca", "STRATA_VISION": "cpu", "STRATA_CONTEXT": "1048576"},
    }
    raw = json.dumps({"data": [{"id": "Qwen3.5-35B-A3B", "capabilities": ["completion"]}]}).encode("utf-8")
    out = json.loads(_enrich_models_payload(raw, cp).decode("utf-8"))
    item = out["data"][0]
    assert item["context_length"] == item["context_window"] == 1048576
    assert "vision" in item["capabilities"]
    assert item["reasoningEfforts"] == {"off": "off", "low": "low", "high": "high", "xhigh": "xhigh"}

    cp.job_recipe = {
        "served_id": "Qwen3.5-35B-A3B",
        "vision": True,
        "env": {"ENGINE": "exl3", "VISION": "1", "CACHE_SIZE": "262144"},
    }
    out_exl3 = json.loads(_enrich_models_payload(raw, cp).decode("utf-8"))
    item_exl3 = out_exl3["data"][0]
    assert item_exl3["context_length"] == item_exl3["context_window"] == 262144
    assert "vision" in item_exl3["capabilities"]
    assert item_exl3["supported_reasoning_levels"] == ["low", "medium", "xhigh"]
    assert item_exl3["reasoningEfforts"] == {"off": "off", "low": "low", "high": "high", "xhigh": "xhigh"}
