# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.11.2"]
# ///
"""Compare equal colab-qwen workloads by aggregate throughput and cost."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def points_for(run: Path) -> list[dict]:
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    measurement = summary["suites"]["workload"]
    report = json.loads((run / measurement["report"]).read_text(encoding="utf-8"))
    start, end = (measurement[key] for key in ("billing_start", "billing_end"))
    if start["assignments"] != 1 or end["assignments"] != 1:
        raise ValueError(f"{run.name}: the account rate cannot be attributed to one allocation")
    if start["cu_per_hour"] == end["cu_per_hour"] and start["cu_per_hour"]:
        rate = start["cu_per_hour"]
    else:
        rate = (end["session_cu"] - start["session_cu"]) * 3600 / measurement["wall_s"]
    if rate <= 0:
        raise ValueError(f"{run.name}: the allocation has no positive measured rate")
    points = []
    for level in report["scenarios"]["burst"]["levels"]:
        result = level["summary"]
        throughput = result["aggregate_output_tps"]
        if not throughput or result["ttft_ms"]["p95"] is None or result["error_requests"]:
            raise ValueError(f"{run.name}: missing completed timed requests")
        points.append({
            "profile": run.name, "recipe": summary["recipe"], "concurrency": level["concurrency"],
            "cu_per_hour": rate, "output_tokens_per_s": throughput,
            "cu_per_million_output_tokens": rate * 1_000_000 / (3600 * throughput),
            "ttft_p95_s": result["ttft_ms"]["p95"] / 1000,
            "output_tokens": result["total_output_tokens"], "prompt_tokens": result["total_prompt_tokens"],
            "requests": result["ok_requests"], "wall_s": result["wall_clock_s"],
        })
    return points


def mark_frontier(points: list[dict]) -> None:
    for point in points:
        cost = point["cu_per_million_output_tokens"]
        speed = point["output_tokens_per_s"]
        point["on_frontier_at_concurrency"] = not any(
            other["concurrency"] == point["concurrency"]
            and other["cu_per_million_output_tokens"] <= cost and other["output_tokens_per_s"] >= speed
            and (other["cu_per_million_output_tokens"] < cost or other["output_tokens_per_s"] > speed)
            for other in points
        )


def plot(points: list[dict], path: Path) -> None:
    concurrency = sorted({p["concurrency"] for p in points})
    figure, axes = plt.subplots(
        1, len(concurrency), figsize=(4.3 * len(concurrency), 4.5), squeeze=False, sharex=True, sharey=True,
    )
    labels = sorted({p["profile"] for p in points})
    palette = plt.get_cmap("tab10")
    colors = {label: palette(i % 10) for i, label in enumerate(labels)}
    for ax, count in zip(axes[0], concurrency, strict=True):
        subset = [p for p in points if p["concurrency"] == count]
        for p in subset:
            b = "D" if p["on_frontier_at_concurrency"] else "o"
            ax.scatter(p["cu_per_million_output_tokens"], p["output_tokens_per_s"],
                       color=colors[p["profile"]], marker=b, s=62, label=p["profile"])
        ax.set_title(f"{count} cliente(s)")
        ax.grid(alpha=.28)
        ax.legend(fontsize=8)
    figure.suptitle("Qwen4 privado · vazão e custo em cargas colab-qwen iguais")
    figure.supxlabel("CU por milhão de tokens gerados")
    figure.supylabel("Tokens gerados/s")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    points = [p for run in args.runs for p in points_for(run)]
    mark_frontier(points)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(points, indent=2) + "\n", encoding="utf-8")
    plot(points, args.out.with_suffix(".png"))


if __name__ == "__main__":
    main()
