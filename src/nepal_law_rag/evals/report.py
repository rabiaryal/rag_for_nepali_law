"""Eval report rendering: markdown + JSON, with a cross-config comparison table."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from nepal_law_rag.evals.answer_metrics import AnswerMetrics
from nepal_law_rag.evals.retrieval_metrics import RetrievalMetrics


@dataclass
class EvalResult:
    """Everything one eval run produced for one configuration."""

    config_name: str
    retrieval: RetrievalMetrics
    answers: AnswerMetrics
    performance: dict[str, float] = field(default_factory=dict)
    thresholds: dict[str, float] = field(default_factory=dict)
    gate_passed: bool = True
    gate_failures: list[str] = field(default_factory=list)
    generated_at: str = field(default_factory=lambda: date.today().isoformat())
    sample_count: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "config_name": self.config_name,
            "generated_at": self.generated_at,
            "sample_count": self.sample_count,
            "retrieval": self.retrieval.as_dict(),
            "answers": self.answers.as_dict(),
            "performance": self.performance,
            "gate": {"passed": self.gate_passed, "failures": self.gate_failures},
        }


def evaluate_thresholds(result: EvalResult, thresholds: dict[str, float]) -> tuple[bool, list[str]]:
    """Compare metrics against gate thresholds. Returns (passed, failures)."""
    checks: list[tuple[str, float | None, float, bool]] = [
        # (metric label, value, threshold, higher_is_better)
        ("recall_at_5", result.retrieval.recall_at_5, thresholds.get("min_recall_at_5", 0.0), True),
        ("mrr", result.retrieval.mrr, thresholds.get("min_mrr", 0.0), True),
        ("ndcg_at_10", result.retrieval.ndcg_at_10, thresholds.get("min_ndcg_at_10", 0.0), True),
        (
            "faithfulness",
            result.answers.faithfulness,
            thresholds.get("min_faithfulness", 0.0),
            True,
        ),
        (
            "answer_correctness",
            result.answers.answer_correctness,
            thresholds.get("min_answer_correctness", 0.0),
            True,
        ),
        (
            "context_precision",
            result.answers.context_precision,
            thresholds.get("min_context_precision", 0.0),
            True,
        ),
        (
            "refusal_accuracy",
            result.answers.refusal_accuracy,
            thresholds.get("min_refusal_accuracy", 0.0),
            True,
        ),
    ]

    failures: list[str] = []
    for label, value, threshold, higher_better in checks:
        if value is None:
            continue  # metric not computed (e.g. no LLM key) -> not gated
        if higher_better and value < threshold:
            failures.append(f"{label}={value:.3f} < threshold {threshold:.3f}")
        elif not higher_better and value > threshold:
            failures.append(f"{label}={value:.3f} > threshold {threshold:.3f}")

    p95 = result.performance.get("p95_latency_ms")
    max_p95 = thresholds.get("max_p95_latency_s")
    if p95 is not None and max_p95 is not None and p95 / 1000.0 > max_p95:
        failures.append(f"p95_latency={p95 / 1000.0:.1f}s > threshold {max_p95}s")

    return (not failures), failures


def _fmt(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "n/a"


def render_markdown(result: EvalResult) -> str:
    """Render one run as a markdown report."""
    r = result.retrieval
    a = result.answers
    p = result.performance

    lines: list[str] = [
        f"# Eval report — {result.config_name}",
        "",
        f"- Generated: {result.generated_at}",
        f"- Questions: {result.sample_count}",
        f"- Gate: **{'PASS' if result.gate_passed else 'FAIL'}**",
        "",
        "## Retrieval metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| recall@5 | {_fmt(r.recall_at_5)} |",
        f"| recall@10 | {_fmt(r.recall_at_10)} |",
        f"| MRR | {_fmt(r.mrr)} |",
        f"| nDCG@10 | {_fmt(r.ndcg_at_10)} |",
        "",
        "## Answer metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| faithfulness | {_fmt(a.faithfulness)} |",
        f"| answer correctness | {_fmt(a.answer_correctness)} |",
        f"| context precision | {_fmt(a.context_precision)} |",
        f"| refusal accuracy | {_fmt(a.refusal_accuracy)} ({a.refusal_count} unanswerable) |",
        "",
        "## Performance",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| p50 latency | {p.get('p50_latency_ms', 0) / 1000:.2f} s |",
        f"| p95 latency | {p.get('p95_latency_ms', 0) / 1000:.2f} s |",
        f"| cost / 1,000 queries | ${p.get('cost_per_1k_queries_usd', 0):.4f} |",
        "",
    ]

    if r.by_language:
        lines += [
            "## Retrieval by language",
            "",
            "| Language | recall@5 | MRR | nDCG@10 | n |",
            "|---|---|---|---|---|",
        ]
        for lang, vals in sorted(r.by_language.items()):
            lines.append(
                f"| {lang} | {_fmt(vals.get('recall_at_5'))} | {_fmt(vals.get('mrr'))} | "
                f"{_fmt(vals.get('ndcg_at_10'))} | {int(vals.get('count', 0))} |"
            )
        lines.append("")

    if a.by_language:
        lines += [
            "## Answers by language",
            "",
            "| Language | faithfulness | correctness | refusal acc. | n |",
            "|---|---|---|---|---|",
        ]
        for lang, answer_vals in sorted(a.by_language.items()):
            lines.append(
                f"| {lang} | {_fmt(answer_vals.get('faithfulness'))} | "
                f"{_fmt(answer_vals.get('answer_correctness'))} | "
                f"{_fmt(answer_vals.get('refusal_accuracy'))} | "
                f"{int(float(answer_vals.get('count', 0) or 0))} |"
            )
        lines.append("")

    if result.gate_failures:
        lines += ["## Gate failures", ""]
        lines += [f"- {f}" for f in result.gate_failures]
        lines.append("")

    return "\n".join(lines)


def render_comparison(results: list[EvalResult]) -> str:
    """One table across configurations (``run_eval.py --compare``)."""
    header = (
        "| Config | recall@5 | recall@10 | MRR | nDCG@10 | faithfulness | "
        "correctness | context prec. | refusal acc. | p95 (s) | $/1k | gate |"
    )
    sep = "|---|---|---|---|---|---|---|---|---|---|---|---|"
    lines = ["# Eval comparison", "", header, sep]
    for r in results:
        p = r.performance
        lines.append(
            f"| {r.config_name} | {_fmt(r.retrieval.recall_at_5)} | {_fmt(r.retrieval.recall_at_10)} | "
            f"{_fmt(r.retrieval.mrr)} | {_fmt(r.retrieval.ndcg_at_10)} | {_fmt(r.answers.faithfulness)} | "
            f"{_fmt(r.answers.answer_correctness)} | {_fmt(r.answers.context_precision)} | "
            f"{_fmt(r.answers.refusal_accuracy)} | {p.get('p95_latency_ms', 0) / 1000:.2f} | "
            f"{p.get('cost_per_1k_queries_usd', 0):.4f} | {'PASS' if r.gate_passed else 'FAIL'} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_report(result: EvalResult, reports_dir: Path) -> tuple[Path, Path]:
    """Write ``eval_<date>_<config>.md`` and ``.json``; returns both paths."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    stem = f"eval_{result.generated_at}_{result.config_name}"
    md_path = reports_dir / f"{stem}.md"
    json_path = reports_dir / f"{stem}.json"

    md_path.write_text(render_markdown(result), encoding="utf-8")
    json_path.write_text(
        json.dumps(result.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return md_path, json_path
