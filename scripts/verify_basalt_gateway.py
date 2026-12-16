"""Text, RGB vision, prefix and long retrieval canaries on the managed Qwen4 profile."""

import argparse
import base64
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from bench_basalt_slots import BASE, status
from probe_qwen4_tool_prefix import make_fixture, make_request, probe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", required=True)
    parser.add_argument("--rgb", type=Path)
    parser.add_argument("--prefix", action="store_true")
    parser.add_argument("--length", type=int)
    args = parser.parse_args()
    state = status()
    if state["stage"] != "ready" or state["allocation"]["session"] != args.session:
        raise RuntimeError("inactive session")
    headers = {"Authorization": "Bearer " + state["local_key"], "Content-Type": "application/json"}

    def chat(content, expected):
        payload = json.dumps(
            {
                "model": "Qwen4",
                "messages": [{"role": "user", "content": content}],
                "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False},
                "temperature": 0,
                "max_tokens": 96,
            }
        ).encode()
        req = Request(BASE + "/v1/chat/completions", data=payload, headers=headers)
        start = time.monotonic()
        with urlopen(req, timeout=1100) as stream:
            obj = json.load(stream)
        choice = obj["choices"][0]
        answer = choice["message"].get("content") or ""
        return {
            "hash": hashlib.sha256(payload).hexdigest(),
            "elapsed": round(time.monotonic() - start, 3),
            "usage": obj["usage"],
            "stop": choice["finish_reason"],
            "match": answer.strip().lower().rstrip(".").replace(" ", "") == expected,
        }

    if args.rgb:
        link = "data:image/png;base64," + base64.b64encode(args.rgb.read_bytes()).decode()

        def vision(index):
            return chat(
                [
                    {"type": "image_url", "image_url": {"url": link}},
                    {
                        "type": "text",
                        "text": f"Case {index}. List the three panels from left to right. Reply with only the three lowercase color names, comma-separated.",
                    },
                ],
                "red,green,blue",
            )

        with ThreadPoolExecutor(max_workers=9) as pool:
            tasks = [pool.submit(vision, i) for i in range(8)]
            text = pool.submit(chat, "What is 17*23? Return only the integer.", "391")
            print(json.dumps({"vision": [t.result() for t in tasks], "text": text.result()}), flush=True)
    if args.prefix:
        instructions, tools = make_fixture("oz-1612")
        for position in (1, 2):
            print(
                json.dumps({"tools": probe(make_request(instructions, tools, position), headers)}), flush=True
            )
    if args.length:
        if not 100 <= args.length <= 1048000:
            raise ValueError("unbounded prompt")
        pad = " apple" * (args.length // 2)
        prompt = (
            "Read the following archive."
            + pad
            + "\nThe archive passcode is JADE839421.\n"
            + pad
            + "\nWhat is the archive passcode? Return only the code."
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            long = pool.submit(chat, prompt, "jade839421")
            if args.length > 100000:
                time.sleep(48)
                print(
                    json.dumps(
                        {
                            "short": chat("What is 17*24? Return only the integer.", "408"),
                            "long_pending": not long.done(),
                        }
                    ),
                    flush=True,
                )
            print(json.dumps({"retrieval": long.result()}), flush=True)


if __name__ == "__main__":
    main()
