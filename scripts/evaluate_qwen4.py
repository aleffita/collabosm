# /// script
# requires-python = ">=3.12"
# dependencies = ["inspect-ai==0.3.296", "inspect-evals==0.30.0", "openai==3.66.0"]
# ///
"""Run published benchmarks against an already allocated collabosm runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = "http://127.0.0.1:3020"
REFERENCE = "2bc882644237e667585dae8e8912499b60d0dfeb"
REFERENCE_SHA256 = "1d3cd21a4a5c1218136e91b584ac15a03ab47fe6ea54e8ffdc937ce44b9d9341"
PROFILES = {
    "vllm": ("vllm", "a0139e2daef27addbc04bc67d589b35ed56be90c", "VLLM_CONTEXT"),
    "basalt": ("basalt-qwen4", "159226e3013b97f8d253ed12e81953cfa95db83a", "BASALT_CONTEXT"),
}


def status(context: int, profile: str) -> dict:
    response = httpx.get(f"{ROOT}/control/status", timeout=20, trust_env=False)
    response.raise_for_status()
    response_data = response.json()
    if response_data["stage"] != "ready" or not response_data.get("allocation"):
        raise SystemExit("Open the requested test profile before running this evaluation")
    runtime = response_data.get("runtime_configuration") or {}
    engine, revision, context_key = PROFILES[profile]
    if runtime.get("ENGINE") != engine or runtime.get("MODEL_REVISION") != revision:
        raise SystemExit(f"This comparison requires the pinned {profile} model and runtime")
    if str(runtime.get(context_key)) != str(context):
        raise SystemExit(f"This comparison requires the {context:,}-token {profile} configuration")
    return response_data


def observation(state: dict) -> dict:
    billing = state.get("balance") or {}
    return {
        "time": time.time(), "reported_at": billing.get("checked_at"),
        "balance_cu": billing.get("cu"), "assignments": billing.get("assignments"),
        "cu_per_hour": billing.get("rate") if billing.get("assignments") == 1 else None,
        "session_cu": state.get("session_cu"),
    }


def run_workload(reference: Path, output: Path, api_key: str) -> dict:
    script = reference / "scripts" / "bench_agent.py"
    if hashlib.sha256(script.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != REFERENCE_SHA256:
        raise SystemExit(f"Use the benchmark from colab-qwen at {REFERENCE}")
    report = output / "workload.json"
    cmd = [
        sys.executable, str(script), "--base-url", f"{ROOT}/v1", "--scenarios", "trajectory,burst",
        "--trajectory-base-tokens", "4096", "--trajectory-turns", "4",
        "--burst-context-tokens", "4096", "--burst-turns", "2",
        "--concurrency", "1,4,8", "--max-tokens", "384", "--seed", "42", "--run-salt", "qwen4-pareto-v1",
        "--no-metrics", "--timeout", "600", "--output", str(report),
    ]
    with (output / "workload.md").open("w", encoding="utf-8") as transcript:
        subprocess.run(cmd, env={**os.environ, "OPENAI_API_KEY": api_key}, stdout=transcript, check=True)
    return {"report": report.name, "reference": REFERENCE, "reference_sha256": REFERENCE_SHA256}


def run_quality(
    suite: str, model: str, output: Path, limit: int | None,
    *, aime_tokens: int = 4096, aime_ids: list[str] | None = None,
) -> dict:
    from inspect_ai import eval as inspect_eval

    human = suite == "humaneval"
    effort = "off" if human else "high"
    compose = Path(__file__).with_name("humaneval-sandbox.yml").resolve()
    template = {"reasoning_effort": effort, "enable_thinking": False} if human else {"reasoning_effort": effort}
    eval_log, = inspect_eval(
        f"inspect_evals/{suite}", model=f"openai-api/collabosm/{model}",
        sandbox=("docker", str(compose)) if human else None,
        temperature=0, seed=42, max_tokens=1024 if human else aime_tokens,
        extra_body={"chat_template_kwargs": template},
        max_connections=8, max_samples=8, limit=limit, sample_id=aime_ids,
        log_dir=str(output / suite), display="plain",
        log_model_api=False, log_samples=True,
    )
    results = eval_log.results
    if eval_log.status != "success" or results is None:
        raise RuntimeError(f"{suite} finished with status={eval_log.status}; inspect {eval_log.location}")
    usage = list(eval_log.stats.model_usage.values())
    accuracy = [s.metrics["accuracy"].value for s in results.scores if "accuracy" in s.metrics]
    if len(accuracy) != 1:
        raise RuntimeError(f"{suite} did not produce its expected accuracy score")
    def strict_last_line(sample):
        import re
        # Visible content only. Avoid passing reasoning or intermediate numbers
        # through the secondary format check.
        text = sample.output.completion.strip()
        last = text.splitlines()[-1].strip() if text else ""
        match = re.fullmatch(r"ANSWER:\s*([0-9]+)", last, re.IGNORECASE)
        return bool(match and int(match[1]) == int(sample.target))

    sample_results = [
        {
            "id": sample.id,
            "epoch": sample.epoch,
            **({"explicit_final_correct": strict_last_line(sample)} if not human else {}),
            "scores": {name: score.value for name, score in (sample.scores or {}).items()},
            "stop_reason": sample.output.choices[0].stop_reason if sample.output.choices else None,
            "output_tokens": sample.output.usage.output_tokens if sample.output.usage else None,
        }
        for sample in eval_log.samples or []
    ]
    return {
        "samples": results.completed_samples, "total_samples": results.total_samples, "accuracy": accuracy[0],
        "prompt_tokens": sum(item.input_tokens for item in usage),
        "output_tokens": sum(item.output_tokens for item in usage),
        "temperature": 0, "seed": 42, "max_tokens": 1024 if human else aime_tokens,
        "reasoning_effort": effort, "limit": limit,
        "sample_results": sample_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--suite", choices=("all", "workload", "aime2025", "humaneval"), default="all")
    parser.add_argument("--profile", choices=PROFILES, default="vllm", help="Pinned runtime/model pair to evaluate")
    parser.add_argument("--limit", type=int, help="Optional development subset for each Inspect task")
    parser.add_argument("--context", type=int, default=1048576, help="Expected configured context window")
    parser.add_argument("--aime-ids", nargs="+", help="Only the selected AIME dataset IDs, separate run")
    parser.add_argument("--aime-tokens", type=int, default=4096, help="Per-item output limit for AIME")
    args = parser.parse_args()
    if args.aime_ids or args.aime_tokens != 4096:
        if args.suite != "aime2025" or args.limit is not None:
            parser.error("Use the AIME-only suite without --limit for an explicit budget or subset")
        if not 1 <= args.aime_tokens <= args.context:
            parser.error("Invalid AIME budget")
    if args.suite in ("all", "workload") and not args.reference:
        parser.error("--reference is required for the colab-qwen workload")
    args.out.mkdir(parents=True, exist_ok=True)
    initial = status(args.context, args.profile)
    endpoint = initial["allocation"]["endpoint"]
    os.environ["COLLABOSM_API_KEY"] = initial["local_key"]
    os.environ["COLLABOSM_BASE_URL"] = f"{ROOT}/v1"
    report = {
        "profile": args.profile, "recipe": initial["selected"], "model": initial["live_model"],
        "runtime": initial["runtime_configuration"],
        "gpu_shape": (initial.get("machine") or {}).get("gpu"),
        "host_ram": (initial.get("machine") or {}).get("ram"),
        "suites": {},
    }
    summary_path = args.out / "summary.json"
    suites = ("workload", "aime2025", "humaneval") if args.suite == "all" else (args.suite,)
    for suite in suites:
        before = status(args.context, args.profile)
        if before["allocation"]["endpoint"] != endpoint or before["runtime_configuration"] != report["runtime"]:
            raise SystemExit("The measured runtime changed between suites")
        billing_start = observation(before)
        started = time.monotonic()
        if suite == "workload":
            result = run_workload(args.reference, args.out, initial["local_key"])
        else:
            result = run_quality(suite, report["model"], args.out, args.limit,
                                 aime_tokens=args.aime_tokens, aime_ids=args.aime_ids)
            if args.aime_ids:
                completed = [str(item["id"]) for item in result["sample_results"]]
                if sorted(completed) != sorted(args.aime_ids):
                    raise RuntimeError("AIME subset mismatch")
                result["requested_ids"] = args.aime_ids
        elapsed = time.monotonic() - started
        after = status(args.context, args.profile)
        if after["allocation"]["endpoint"] != endpoint or after["runtime_configuration"] != report["runtime"]:
            raise SystemExit("The measured runtime changed during the suite")
        report["suites"][suite] = {
            **result, "wall_s": elapsed, "billing_start": billing_start, "billing_end": observation(after),
        }
        pending_summary = summary_path.with_suffix(".json.tmp")
        pending_summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        pending_summary.replace(summary_path)


if __name__ == "__main__":
    main()
