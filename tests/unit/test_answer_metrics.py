"""Unit tests for answer metrics (refusal accuracy, latency/cost aggregates)."""

from __future__ import annotations

from nepal_law_rag.evals.answer_metrics import (
    AnswerMetrics,
    aggregate_latency_cost,
    compute_answer_metrics,
    refusal_accuracy,
)


def test_refusal_accuracy_all_correct() -> None:
    samples = [
        {"expected_refusal": True, "refused": True, "language": "ne"},
        {"expected_refusal": False, "refused": False, "language": "en"},
    ]
    assert refusal_accuracy(samples) == 1.0


def test_refusal_accuracy_partial() -> None:
    samples = [
        {"expected_refusal": True, "refused": False},  # hallucinated
        {"expected_refusal": True, "refused": True},
        {"expected_refusal": False, "refused": True},
    ]
    assert abs(refusal_accuracy(samples) - (1 / 3)) < 1e-9


def test_refusal_accuracy_empty_is_none() -> None:
    assert refusal_accuracy([]) is None


def test_compute_answer_metrics_without_llm_key() -> None:
    """No API key -> Ragas skipped (None), refusal accuracy still computed."""
    from nepal_law_rag.config import LLMConfig

    answers = [
        {"question": "q", "answer": "a", "contexts": ["c"], "reference": "r", "language": "en"}
    ]
    refusals = [{"expected_refusal": True, "refused": True, "language": "ne"}]
    metrics = compute_answer_metrics(answers, refusals, LLMConfig(), api_key="")
    assert metrics.faithfulness is None
    assert metrics.answer_correctness is None
    assert metrics.refusal_accuracy == 1.0
    assert metrics.count == 1
    assert metrics.refusal_count == 1
    dumped = metrics.as_dict()
    assert dumped["faithfulness"] is None
    assert dumped["refusal_accuracy"] == 1.0


def test_answer_metrics_by_language() -> None:
    from nepal_law_rag.config import LLMConfig

    answers = [
        {"question": "q1", "answer": "a", "contexts": ["c"], "reference": "r", "language": "ne"},
        {"question": "q2", "answer": "a", "contexts": ["c"], "reference": "r", "language": "en"},
    ]
    refusals = [
        {"expected_refusal": True, "refused": True, "language": "ne"},
        {"expected_refusal": True, "refused": False, "language": "en"},
    ]
    metrics = compute_answer_metrics(answers, refusals, LLMConfig(), api_key="")
    assert set(metrics.by_language) == {"en", "ne"}
    assert metrics.by_language["ne"]["refusal_accuracy"] == 1.0
    assert metrics.by_language["en"]["refusal_accuracy"] == 0.0
    assert metrics.by_language["ne"]["count"] == 1.0


def test_aggregate_latency_percentiles() -> None:
    latencies = list(range(100, 1100, 100))  # 100..1000
    costs = [0.001] * len(latencies)
    stats = aggregate_latency_cost(latencies, costs, total_queries=len(latencies))
    assert stats["p50_latency_ms"] == 500.0
    assert stats["p95_latency_ms"] == 900.0
    assert abs(stats["cost_per_1k_queries_usd"] - 1.0) < 1e-9
    assert stats["total_queries"] == 10.0


def test_aggregate_latency_empty() -> None:
    stats = aggregate_latency_cost([], [], 0)
    assert stats["p50_latency_ms"] == 0.0
    assert stats["p95_latency_ms"] == 0.0


def test_answer_metrics_defaults() -> None:
    m = AnswerMetrics()
    assert m.faithfulness is None
    assert m.as_dict()["count"] == 0
