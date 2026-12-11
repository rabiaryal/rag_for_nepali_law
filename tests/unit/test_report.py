"""Unit tests for eval reporting and the quality gate."""

from __future__ import annotations

from pathlib import Path

from nepal_law_rag.evals.answer_metrics import AnswerMetrics
from nepal_law_rag.evals.report import (
    EvalResult,
    evaluate_thresholds,
    render_comparison,
    render_markdown,
    write_report,
)
from nepal_law_rag.evals.retrieval_metrics import RetrievalMetrics

THRESHOLDS = {
    "min_recall_at_5": 0.55,
    "min_mrr": 0.45,
    "min_ndcg_at_10": 0.45,
    "min_faithfulness": 0.70,
    "min_answer_correctness": 0.55,
    "min_context_precision": 0.50,
    "min_refusal_accuracy": 0.80,
    "max_p95_latency_s": 30.0,
}


def _good_result(name: str = "hybrid_rerank") -> EvalResult:
    return EvalResult(
        config_name=name,
        retrieval=RetrievalMetrics(
            recall_at_5=0.8,
            recall_at_10=0.9,
            mrr=0.7,
            ndcg_at_10=0.75,
            count=132,
            by_language={"ne": {"recall_at_5": 0.78, "mrr": 0.68, "ndcg_at_10": 0.72, "count": 66}},
        ),
        answers=AnswerMetrics(
            faithfulness=0.9,
            answer_correctness=0.75,
            context_precision=0.8,
            refusal_accuracy=0.93,
            count=117,
            refusal_count=15,
        ),
        performance={
            "p50_latency_ms": 1200.0,
            "p95_latency_ms": 4000.0,
            "cost_per_1k_queries_usd": 1.25,
        },
        thresholds=THRESHOLDS,
        sample_count=132,
    )


def test_gate_passes_when_all_metrics_above_thresholds() -> None:
    result = _good_result()
    passed, failures = evaluate_thresholds(result, THRESHOLDS)
    assert passed is True
    assert failures == []
    assert result.gate_passed is True


def test_gate_fails_when_recall_drops() -> None:
    result = _good_result()
    result.retrieval.recall_at_5 = 0.30
    passed, failures = evaluate_thresholds(result, THRESHOLDS)
    assert passed is False
    assert any("recall_at_5" in f for f in failures)


def test_gate_fails_when_p95_latency_exceeds_limit() -> None:
    result = _good_result()
    result.performance["p95_latency_ms"] = 45_000.0  # 45s > 30s
    passed, failures = evaluate_thresholds(result, THRESHOLDS)
    assert passed is False
    assert any("p95_latency" in f for f in failures)


def test_gate_ignores_metrics_that_were_not_computed() -> None:
    """A missing Ragas metric (no API key) must not fail the gate."""
    result = _good_result()
    result.answers.faithfulness = None
    result.answers.context_precision = None
    passed, _failures = evaluate_thresholds(result, THRESHOLDS)
    assert passed is True


def test_gate_fails_on_low_refusal_accuracy() -> None:
    result = _good_result()
    result.answers.refusal_accuracy = 0.2
    passed, failures = evaluate_thresholds(result, THRESHOLDS)
    assert passed is False
    assert any("refusal_accuracy" in f for f in failures)


def test_render_markdown_contains_key_sections() -> None:
    md = render_markdown(_good_result())
    assert "# Eval report" in md
    assert "recall@5" in md
    assert "faithfulness" in md
    assert "by language" in md
    assert "PASS" in md


def test_render_markdown_reports_gate_failures() -> None:
    result = _good_result()
    result.retrieval.mrr = 0.1
    passed, failures = evaluate_thresholds(result, THRESHOLDS)
    result.gate_passed = passed
    result.gate_failures = failures
    md = render_markdown(result)
    assert "FAIL" in md
    assert "Gate failures" in md


def test_write_report_creates_md_and_json(tmp_path: Path) -> None:
    md_path, json_path = write_report(_good_result(), tmp_path)
    assert md_path.exists()
    assert json_path.exists()
    assert md_path.name.startswith("eval_")
    assert "hybrid_rerank" in md_path.name
    assert md_path.read_text(encoding="utf-8").startswith("# Eval report")
    import json

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["config_name"] == "hybrid_rerank"
    assert payload["retrieval"]["recall_at_5"] == 0.8


def test_render_comparison_has_row_per_config() -> None:
    table = render_comparison([_good_result("dense_only"), _good_result("hybrid_rerank")])
    assert "| dense_only |" in table
    assert "| hybrid_rerank |" in table
    assert table.count("\n") >= 4
