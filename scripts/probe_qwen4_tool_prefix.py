"""Replay the recorded Qwen4 Responses tool-prefix latency fixture."""

import argparse
import hashlib
import json
import time
from urllib.request import Request, urlopen

ROOT = "http://127.0.0.1:3020"


def make_fixture(tag: str) -> tuple[str, list[dict]]:
    description = (
        "Read a value from the example workspace and summarize it. Interpret the supplied string "
        "as a case-sensitive reference. Return only the selected example data and pass along its source label."
    )
    tools = []
    for index in range(16):
        properties = {
            f"field_{field:02}": {
                "type": "string",
                "description": f"Optional attribute {index:02}.{field:02}. {description}",
            }
            for field in range(12)
        }
        prefix = f"Latency fixture {tag}. " if index == 0 else ""
        tools.append({
            "type": "function", "name": f"sample_reference_{index:02}",
            "description": prefix + "Look up a harmless fixture record. " + description,
            "parameters": {"type": "object", "properties": properties, "additionalProperties": False},
        })
    rules = (
        "Review only the given example. Preserve spelling. Use concise language and ordinary words. "
        "Return the result directly and avoid calling any function. "
    )
    return f"Latency probe {tag}. " + rules * 45, tools


def reverse_keys(value):
    if isinstance(value, dict):
        return {key: reverse_keys(item) for key, item in reversed(list(value.items()))}
    if isinstance(value, list):
        return [reverse_keys(item) for item in value]
    return value


def make_request(instructions: str, tools: list[dict], position: int) -> bytes:
    return json.dumps({
        "model": "Qwen4", "instructions": instructions,
        "input": f"Repeat the keyword RED once, then stop. Payload marker: {position}.",
        "tools": tools, "tool_choice": "none", "reasoning": {"effort": "none"},
        "temperature": 0, "max_output_tokens": 32, "store": False, "stream": True,
    }).encode()


def probe(payload: bytes, headers: dict) -> dict:
    first_token, first_text, final = None, None, {}
    request = Request(ROOT + "/v1/responses", data=payload, headers=headers)
    started = time.monotonic()
    with urlopen(request, timeout=90) as stream:
        for line in stream:
            if not line.startswith(b"data: {"):
                continue
            event = json.loads(line[6:])
            kind = event.get("type")
            if kind in {"response.output_text.delta", "response.reasoning_text.delta"} and event.get("delta"):
                elapsed = time.monotonic() - started
                if first_token is None:
                    first_token = elapsed
                if kind == "response.output_text.delta" and first_text is None:
                    first_text = elapsed
            if kind in {"response.completed", "response.incomplete", "response.failed"}:
                final = event["response"]
    usage = final.get("usage") or {}
    return {
        "request_sha256": hashlib.sha256(payload).hexdigest(),
        "status": final.get("status"), "input": usage.get("input_tokens"), "output": usage.get("output_tokens"),
        "cached": (usage.get("input_tokens_details") or {}).get("cached_tokens"),
        "reasoning_tokens": (usage.get("output_tokens_details") or {}).get("reasoning_tokens"),
        "incomplete_reason": (final.get("incomplete_details") or {}).get("reason"),
        "first_token_s": round(first_token, 3) if first_token is not None else None,
        "ttft_s": round(first_text, 3) if first_text is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True, help="Use the same fresh tag across runtime restarts")
    parser.add_argument("--context", type=int, default=1048576)
    args = parser.parse_args()
    with urlopen(ROOT + "/control/status", timeout=12) as response:
        state = json.load(response)
    config = state.get("runtime_configuration") or {}
    if state.get("stage") != "ready" or state.get("active_requests") or not state.get("allocation"):
        raise SystemExit("Run the fixture against a ready runtime with no active requests")
    if str(config.get("VLLM_CONTEXT")) != str(args.context):
        raise SystemExit(f"Expected a vLLM context of {args.context:,} tokens")

    headers = {"Authorization": "Bearer " + state["local_key"], "Content-Type": "application/json"}
    instructions, tools = make_fixture(args.tag)
    cases = (
        ("cold", tools), ("stable_turn", tools), ("schema_keys_reordered", reverse_keys(tools)),
        ("stable_again", tools), ("tools_reordered", list(reversed(tools))), ("stable_last", tools),
    )
    for position, (case, catalog) in enumerate(cases, start=1):
        row = probe(make_request(instructions, catalog, position), headers)
        print(json.dumps({"case": case, **row}), flush=True)


if __name__ == "__main__":
    main()
