"""Charts for the retrieval-improvement experiments (reports/benchmarks/experiments.json).

Writes fig1..fig5 PNGs next to the data. Usage:
    uv run --with matplotlib python scripts/plot_experiments.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BENCH = Path(__file__).resolve().parents[1] / "reports" / "benchmarks"
GREY, BLUE, ORANGE, RED, GREEN = "#9ca3af", "#2563eb", "#f59e0b", "#dc2626", "#16a34a"
TARGET = 0.55
LOG = json.loads((BENCH / "experiments.json").read_text())


def rec(tag: str, mode: str, gold: str) -> dict:
    for r in LOG:
        if r["tag"] == tag and r["mode"] == mode and r.get("gold", "golden") == gold:
            return r["all"]
    raise KeyError((tag, mode, gold))


def finish(fig, ax, name: str, title: str, ylabel: str = "recall@5") -> None:
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(BENCH / name, dpi=150)
    plt.close(fig)
    print("written", name)


def bars(ax, labels, values, colors) -> None:
    b = ax.bar(labels, values, color=colors, width=0.6)
    ax.bar_label(b, fmt="%.3f", padding=3)


# 1. Same index, two answer keys: the evaluation itself was the biggest problem.
fig, ax = plt.subplots(figsize=(6.5, 4.5))
bars(
    ax,
    ["Original\nanswer key", "Rebuilt\nanswer key"],
    [rec("E0", "dense", "golden")["recall@5"], rec("E0", "dense", "golden_v2")["recall@5"]],
    [GREY, BLUE],
)
ax.axhline(TARGET, ls="--", color=RED, label=f"Release target ({TARGET})")
ax.legend()
finish(fig, ax, "fig1_answer_key.png", "Same index, different answer key (dense search)")

# 2. Progress step by step (dense and hybrid), rebuilt key.
steps = [
    ("E0", "OCR text,\noriginal chunker"),
    ("E1", "+ chunker v2"),
    ("E2", "+ context\nheaders"),
]
fig, ax = plt.subplots(figsize=(8, 4.8))
x = range(len(steps))
w = 0.38
for i, (mode, color, label) in enumerate(
    (("dense", BLUE, "Dense search"), ("hybrid", ORANGE, "Hybrid (equal keyword weight)"))
):
    vals = [rec(t, mode, "golden_v2")["recall@5"] for t, _ in steps]
    pos = [k + (i - 0.5) * w for k in x]
    b = ax.bar(pos, vals, w, label=label, color=color)
    ax.bar_label(b, fmt="%.3f", padding=3)
ax.axhline(TARGET, ls="--", color=RED, label=f"Release target ({TARGET})")
ax.set_xticks(list(x), [s for _, s in steps])
ax.legend(loc="upper left")
finish(fig, ax, "fig2_progress.png", "Retrieval recall@5 after each fix")

# 3. Recall ceiling: how far down the list is the right section?
fig, ax = plt.subplots(figsize=(7.5, 4.8))
ks = [1, 5, 10, 20, 50, 100]
for tag, name, color in (
    ("E0", "E0 OCR + original chunker", GREY),
    ("E1", "E1 + chunker v2", ORANGE),
    ("E2", "E2 + context headers", BLUE),
):
    r = rec(tag, "dense", "golden_v2")
    ax.plot(ks, [r[f"recall@{k}"] for k in ks], marker="o", label=name, color=color)
ax.set_xscale("log")
ax.set_xticks(ks, [str(k) for k in ks])
ax.set_xlabel("k (results considered)")
ax.legend(loc="lower right")
finish(
    fig,
    ax,
    "fig3_recall_ceiling.png",
    "Recall ceiling: right section within the top k (dense)",
    "recall@k",
)

# 4. Keyword weight sweep.
fig, ax = plt.subplots(figsize=(7.5, 4.6))
weights = [
    ("1.0", rec("E2", "hybrid", "golden_v2")),
    ("0.5", rec("E3_w0.5", "hybrid", "golden_v2")),
    ("0.25", rec("E3_w0.25", "hybrid", "golden_v2")),
    ("0.1", rec("E3_w0.1", "hybrid", "golden_v2")),
]
ax.plot(
    [w for w, _ in weights],
    [r["recall@5"] for _, r in weights],
    marker="o",
    color=ORANGE,
    label="Hybrid",
)
for w, r in weights:
    ax.annotate(
        f"{r['recall@5']:.3f}",
        (w, r["recall@5"]),
        textcoords="offset points",
        xytext=(0, 8),
        ha="center",
    )
ax.axhline(
    rec("E2", "dense", "golden_v2")["recall@5"],
    color=BLUE,
    ls="-",
    label="Dense only (no keyword search)",
)
ax.set_xlabel("Keyword search weight in rank fusion (1.0 = equal to dense)")
ax.legend(loc="lower right")
finish(fig, ax, "fig4_keyword_weight.png", "Keyword search never beat dense-only")

# 5. Final comparison from the full eval (parsed from its markdown table).
final = BENCH / "final_comparison.md"
if final.exists():
    rows = []
    for line in final.read_text().splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) > 9 and re.match(r"^[a-z_]+ \(", cells[0]):
            rows.append((cells[0].split(" ")[0], float(cells[1]), float(cells[9])))
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(8, 4.6))
    b = ax.barh([r[0] for r in rows], [r[1] for r in rows], color=BLUE)
    ax.bar_label(b, labels=[f"{r[1]:.3f}  ({r[2]:.1f}s p95)" for r in rows], padding=4)
    ax.axvline(TARGET, ls="--", color=RED, label=f"Release target ({TARGET})")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("recall@5")
    ax.legend(loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Final comparison (best index, rebuilt answer key)")
    fig.tight_layout()
    fig.savefig(BENCH / "fig5_final.png", dpi=150)
    print("written fig5_final.png")
