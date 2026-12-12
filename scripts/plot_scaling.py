"""Charts for the latency and load-test work (latency.json, load_test.json).

Writes fig6_latency_steps.png and fig7_load_test.png next to the data. Usage:
    uv run --with matplotlib python scripts/plot_scaling.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BENCH = Path(__file__).resolve().parents[1] / "reports" / "benchmarks"
BLUE, ORANGE, RED, GREEN, GREY = "#2563eb", "#f59e0b", "#dc2626", "#16a34a", "#9ca3af"


def clean(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)


def fig6() -> None:
    lat = {r["tag"]: r for r in json.loads((BENCH / "latency.json").read_text())}
    steps = [
        ("L0", "Rerank 30\n(baseline)"),
        ("L1", "Rerank 15"),
        ("L2", "Rerank 10"),
        ("L3", "Rerank 15,\n256 tokens"),
        ("L4", "No reranker"),
    ]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    x = range(len(steps))
    search = [lat[t]["search_ms"]["p50"] for t, _ in steps]
    rerank = [lat[t]["rerank_ms"]["p50"] for t, _ in steps]
    ax.bar(x, search, color=BLUE, label="Embed + vector search")
    ax.bar(x, rerank, bottom=search, color=ORANGE, label="Rerank")
    for i, (t, _) in enumerate(steps):
        total = lat[t]["retrieval_ms"]["p50"]
        ax.text(
            i,
            total + 60,
            f"{total:,.0f} ms\nrecall@5 {lat[t]['recall@5']:.2f}",
            ha="center",
            fontsize=9,
        )
    ax.axhline(500, color=RED, linestyle="--", label="Retrieval budget (500 ms)")
    ax.set_xticks(list(x), [s for _, s in steps])
    ax.set_ylabel("Retrieval time, median (ms)")
    ax.set_ylim(0, 4400)
    ax.set_title("Retrieval latency after each change (40 questions, laptop)")
    ax.legend(loc="upper right")
    clean(ax)
    fig.tight_layout()
    fig.savefig(BENCH / "fig6_latency_steps.png", dpi=150)
    plt.close(fig)
    print("written fig6_latency_steps.png")


def fig7() -> None:
    runs = {r["tag"]: r for r in json.loads((BENCH / "load_test.json").read_text())}
    old = runs["S0"]["levels"]
    new = runs["S1"]["levels"] + runs["S1b"]["levels"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5))
    for ax, key, label in (
        (a, "rps", "Requests per second"),
        (b, "ttft_s", "Time to first token, p95 (s)"),
    ):
        for data, name, color in (
            (old, "Before: hybrid + reranker", RED),
            (new, "After: dense, no reranker", GREEN),
        ):
            xs = [lv["concurrency"] for lv in data]
            ys = [lv[key] if key == "rps" else lv[key]["p95"] for lv in data]
            ax.plot(xs, ys, marker="o", color=color, label=name)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
        ax.set_xlabel("Concurrent users")
        ax.set_ylabel(label)
        clean(ax)
    a.axhline(22, color=GREY, linestyle="--", label="Target: 22 RPS average")
    b.axhline(3, color=GREY, linestyle="--", label="Target: 3 s")
    b.set_yscale("log")
    b.set_yticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
    a.set_yscale("log")
    a.set_yticks([0.1, 0.3, 1, 3, 10, 22], ["0.1", "0.3", "1", "3", "10", "22"])
    a.legend()
    b.legend()
    fig.suptitle("Load test through the API (Docker, 1 worker, real LLM calls)")
    fig.tight_layout()
    fig.savefig(BENCH / "fig7_load_test.png", dpi=150)
    plt.close(fig)
    print("written fig7_load_test.png")


if __name__ == "__main__":
    fig6()
    fig7()
