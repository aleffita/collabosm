import asyncio
import json

import httpx
import pytest
from scripts.bench_control import load_cases, request


def test_replay_scores_final_answer_and_keeps_request_options():
    original = {
        "messages": [{"role": "user", "content": "Quanto é 17 × 23? Responda só com o número."}],
        "chat_template_kwargs": {"reasoning_effort": "high"},
        "max_completion_tokens": 64,
        "temperature": 0,
    }
    case = {"id": "arithmetic", "request": original, "expect": "391"}

    def upstream(req):
        sent = json.loads(req.content)
        assert sent == {**original, "model": "active", "stream": True,
                        "stream_options": {"include_usage": True}}
        return httpx.Response(200, content=(
            b': waiting for inference\n\n'
            b'data: {"choices":[{"delta":{"reasoning_content":"Calculate."}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"391"}}]}\n\n'
            b'data: {"usage":{"prompt_tokens":32,"completion_tokens":10}}\n\n'
            b'data: [DONE]\n\n'
        ))

    async def run():
        async with httpx.AsyncClient(base_url="http://127.0.0.1", transport=httpx.MockTransport(upstream)) as client:
            return await request(client, "active", "0-0", 16, 0, False, case)

    result = asyncio.run(run())
    assert result["ok"] and result["expected_match"]
    assert result["reasoning_chars"] == 10
    assert result["ttft_s"] <= result["answer_ttft_s"]
    assert "answer" not in result and "request" not in result


def test_replay_rejects_duplicate_case_ids(tmp_path):
    path = tmp_path / "cases.jsonl"
    line = json.dumps({"id": "repeat", "request": {"messages": [{"role": "user", "content": "Oi"}]}})
    path.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unique id"):
        load_cases(path)
