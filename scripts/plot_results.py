"""Chart retrieval recall@5 before and after OCR.

Reads reports/benchmarks/before_ocr.json and, once it exists, after_ocr.json
(same shape). Writes reports/benchmarks/recall_comparison.png.

Usage: uv run --with matplotlib python scripts/plot_results.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BENCH = Path(__file__).resolve().parents[1] / "reports" / "benchmarks"
TARGET = 0.55


def main() -> None:
    runs = [
        json.loads((BENCH / name).read_text())
        for name in ("before_ocr.json", "after_ocr.json")
        if (BENCH / name).exists()
    ]
    configs = list(runs[0]["retrieval"])
    width = 0.7 / len(runs)

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (run, color) in enumerate(zip(runs, ("#9ca3af", "#2563eb"), strict=False)):
        positions = [x + (i - (len(runs) - 1) / 2) * width for x in range(len(configs))]
        values = [run["retrieval"][c]["recall_at_5"] for c in configs]
        bars = ax.bar(positions, values, width, label=run["label"], color=color)
        ax.bar_label(bars, fmt="%.3f", padding=3)

    ax.axhline(TARGET, linestyle="--", color="#dc2626", label=f"Release target ({TARGET})")
    ax.set_xticks(range(len(configs)), configs)
    ax.set_ylim(0, 1)
    ax.set_ylabel("recall@5")
    ax.set_title("Retrieval recall@5 by configuration")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = BENCH / "recall_comparison.png"
    fig.savefig(out, dpi=150)
    print(f"written: {out}")


if __name__ == "__main__":
    main()
