"""Answer metrics: Ragas wrappers (faithfulness, answer correctness, context
precision) plus refusal accuracy on unanswerable questions.

Ragas is optional at runtime: when its LLM dependencies are unavailable or no
API key is configured, metrics degrade to ``None`` so retrieval-only eval runs
still work. Refusal accuracy never needs an LLM.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, cast

from nepal_law_rag.config import LLMConfig

logger = logging.getLogger(__name__)


@dataclass
class AnswerMetrics:
    """Aggregate answer-quality metrics for one configuration."""

    faithfulness: float | None = None
    answer_correctness: float | None = None
    context_precision: float | None = None
    refusal_accuracy: float | None = None
    count: int = 0
    refusal_count: int = 0
    by_language: dict[str, dict[str, float | None]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        def _round(value: float | None) -> float | None:
            return round(value, 4) if value is not None else None

        return {
            "faithfulness": _round(self.faithfulness),
            "answer_correctness": _round(self.answer_correctness),
            "context_precision": _round(self.context_precision),
            "refusal_accuracy": _round(self.refusal_accuracy),
            "count": self.count,
            "refusal_count": self.refusal_count,
            "by_language": {
                lang: {k: _round(v) if isinstance(v, float) else v for k, v in vals.items()}
                for lang, vals in self.by_language.items()
            },
        }


def refusal_accuracy(
    predictions: list[dict[str, Any]],
) -> float | None:
    """Accuracy of the "I don't know" path on unanswerable questions.

    Each item: ``{"expected_refusal": bool, "refused": bool, "language": ...}``.
    """
    relevant = [p for p in predictions if p.get("expected_refusal") is not None]
    if not relevant:
        return None
    correct = sum(1 for p in relevant if bool(p.get("refused")) == bool(p.get("expected_refusal")))
    return correct / len(relevant)


def _mean(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    if not present:
        return None
    return sum(present) / len(present)


def compute_ragas_metrics(
    samples: list[dict[str, Any]], llm_config: LLMConfig, api_key: str
) -> dict[str, float | None]:
    """Run Ragas faithfulness / answer correctness / context precision.

    ``samples`` items need keys: ``question``, ``answer``, ``contexts`` (list of
    strings), ``reference``. Returns ``{metric: value}``; values are None when
    Ragas cannot run (missing key / import error).
    """
    if not samples:
        return {"faithfulness": None, "answer_correctness": None, "context_precision": None}
    if not api_key:
        logger.info("No LLM API key; skipping Ragas metrics")
        return {"faithfulness": None, "answer_correctness": None, "context_precision": None}

    try:
        import os

        from datasets import Dataset
        from ragas import RunConfig, evaluate
        from ragas.metrics import AnswerCorrectness, ContextPrecision, Faithfulness
    except ImportError as exc:  # pragma: no cover - optional dependency path
        logger.warning("Ragas unavailable (%s); skipping answer metrics", exc)
        return {"faithfulness": None, "answer_correctness": None, "context_precision": None}

    # Pass the judge LLM and embeddings explicitly. Relying on Ragas' environment
    # defaults builds a *synchronous* embeddings client, which makes AnswerCorrectness
    # fail with "Cannot use aembed_text() with a synchronous client" (score = NaN).
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from pydantic import SecretStr

    judge = ChatOpenAI(
        model=llm_config.model,
        api_key=SecretStr(api_key),
        base_url=llm_config.base_url,
        temperature=0.0,
    )
    embeddings = OpenAIEmbeddings(
        model=os.environ.get("NPL_RAG_EVAL_EMBEDDING_MODEL", "text-embedding-3-small"),
        api_key=SecretStr(api_key),
        base_url=llm_config.base_url,
    )

    dataset = Dataset.from_list(samples)
    try:
        result = evaluate(
            dataset,
            metrics=[Faithfulness(), AnswerCorrectness(), ContextPrecision()],
            llm=judge,
            embeddings=embeddings,
            # Ragas defaults (16 workers, 180 s) cause TimeoutError -> NaN on laptops
            # and rate-limited keys; fewer workers with a longer timeout are reliable.
            run_config=RunConfig(max_workers=4, timeout=300),
        )
    except Exception as exc:
        logger.warning("Ragas evaluation failed: %s", exc)
        return {"faithfulness": None, "answer_correctness": None, "context_precision": None}

    # ragas>=0.4: EvaluationResult is not a mapping; per-sample scores live in a DataFrame.
    frame = cast(Any, result).to_pandas()
    scores: dict[str, float | None] = {}
    for key in ("faithfulness", "answer_correctness", "context_precision"):
        if key not in frame:
            scores[key] = None
            continue
        column = frame[key].dropna()
        if len(column) < len(frame):
            logger.warning(
                "Ragas: %d/%d samples had NaN %s", len(frame) - len(column), len(frame), key
            )
        scores[key] = float(column.mean()) if len(column) else None
    return scores


def compute_answer_metrics(
    answer_samples: list[dict[str, Any]],
    refusal_samples: list[dict[str, Any]],
    llm_config: LLMConfig,
    api_key: str,
) -> AnswerMetrics:
    """Combine Ragas metrics with refusal accuracy, overall and by language."""
    ragas_scores = compute_ragas_metrics(answer_samples, llm_config, api_key)
    ref_acc = refusal_accuracy(refusal_samples)

    metrics = AnswerMetrics(
        faithfulness=ragas_scores.get("faithfulness"),
        answer_correctness=ragas_scores.get("answer_correctness"),
        context_precision=ragas_scores.get("context_precision"),
        refusal_accuracy=ref_acc,
        count=len(answer_samples),
        refusal_count=len(refusal_samples),
    )

    # Per-language breakdown.
    languages = {str(s.get("language", "unknown")) for s in answer_samples} | {
        str(s.get("language", "unknown")) for s in refusal_samples
    }
    for lang in sorted(languages):
        answers = [s for s in answer_samples if str(s.get("language")) == lang]
        refusals = [s for s in refusal_samples if str(s.get("language")) == lang]
        lang_ragas = compute_ragas_metrics(answers, llm_config, api_key) if answers else {}
        metrics.by_language[lang] = {
            "faithfulness": lang_ragas.get("faithfulness"),
            "answer_correctness": lang_ragas.get("answer_correctness"),
            "context_precision": lang_ragas.get("context_precision"),
            "refusal_accuracy": refusal_accuracy(refusals),
            "count": float(len(answers)),
        }
    return metrics


def aggregate_latency_cost(
    latencies_ms: list[float],
    costs_usd: list[float],
    total_queries: int,
) -> dict[str, float]:
    """p50/p95 latency and projected cost per 1,000 queries."""
    if not latencies_ms:
        return {"p50_latency_ms": 0.0, "p95_latency_ms": 0.0, "cost_per_1k_queries_usd": 0.0}
    ordered = sorted(latencies_ms)
    p50 = ordered[int(0.50 * (len(ordered) - 1))]
    p95 = ordered[int(0.95 * (len(ordered) - 1))]
    mean_cost = sum(costs_usd) / len(costs_usd) if costs_usd else 0.0
    return {
        "p50_latency_ms": round(p50, 2),
        "p95_latency_ms": round(p95, 2),
        "cost_per_1k_queries_usd": round(mean_cost * 1000, 4),
        "total_queries": float(total_queries),
    }
