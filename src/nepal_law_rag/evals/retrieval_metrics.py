"""Retrieval metrics: recall@k, MRR, nDCG@k.

Implemented here rather than via Ragas so the definitions are explicit and
unit-testable. Relevance is judged against labelled source pages from the
golden set: a retrieved chunk is relevant when its (doc_id, page) pair appears
in the gold set for that question.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

GoldKey = tuple[str, str | None, int | None]


def _norm_section(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return None if text in {"", "None"} else text


def _gold_keys(gold: Iterable[dict[str, Any]]) -> set[GoldKey]:
    """Normalize gold labels to ``(doc_id, section, page)`` triples."""
    keys: set[GoldKey] = set()
    for item in gold:
        page = item.get("page")
        keys.add(
            (
                str(item.get("doc_id", "")),
                _norm_section(item.get("section")),
                int(page) if page is not None else None,
            )
        )
    return keys


def _matches(retrieved: dict[str, Any], key: GoldKey) -> bool:
    """Does a retrieved chunk satisfy one gold label?

    Section labels are the strictest (same doc and same section number); page
    labels need the same page; a bare doc label matches any chunk of the doc.
    """
    g_doc, g_section, g_page = key
    if str(retrieved.get("doc_id", "")) != g_doc:
        return False
    if g_section is not None:
        return _norm_section(retrieved.get("section")) == g_section
    if g_page is not None:
        page = retrieved.get("page")
        return page is not None and int(page) == g_page
    return True


def is_relevant(retrieved: dict[str, Any], gold: set[GoldKey]) -> bool:
    """A chunk is relevant if it satisfies any gold label."""
    return any(_matches(retrieved, key) for key in gold)


def recall_at_k(retrieved: list[dict[str, Any]], gold: Iterable[dict[str, Any]], k: int) -> float:
    """Fraction of gold labels satisfied by at least one top-k chunk."""
    gold_keys = _gold_keys(gold)
    if not gold_keys:
        return 0.0
    top = retrieved[:k]
    hits = sum(1 for key in gold_keys if any(_matches(item, key) for item in top))
    return hits / len(gold_keys)


def reciprocal_rank(retrieved: list[dict[str, Any]], gold: Iterable[dict[str, Any]]) -> float:
    """1/rank of the first relevant result (0 if none)."""
    gold_keys = _gold_keys(gold)
    if not gold_keys:
        return 0.0
    for rank, item in enumerate(retrieved, start=1):
        if is_relevant(item, gold_keys):
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[dict[str, Any]], gold: Iterable[dict[str, Any]], k: int) -> float:
    """Normalized discounted cumulative gain with binary relevance.

    Each gold label can be credited at most once, so repeated chunks from the
    same gold section do not add gain and nDCG stays in [0, 1].
    """
    gold_keys = _gold_keys(gold)
    if not gold_keys:
        return 0.0

    unmatched = set(gold_keys)
    dcg = 0.0
    for rank, item in enumerate(retrieved[:k], start=1):
        if not unmatched:
            break
        for key in list(unmatched):
            if _matches(item, key):
                dcg += 1.0 / math.log2(rank + 1)
                unmatched.discard(key)
                break

    ideal_hits = min(len(gold_keys), k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


@dataclass
class RetrievalMetrics:
    """Aggregate retrieval metrics for one configuration."""

    recall_at_5: float = 0.0
    recall_at_10: float = 0.0
    mrr: float = 0.0
    ndcg_at_10: float = 0.0
    count: int = 0
    by_language: dict[str, dict[str, float]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "recall_at_5": round(self.recall_at_5, 4),
            "recall_at_10": round(self.recall_at_10, 4),
            "mrr": round(self.mrr, 4),
            "ndcg_at_10": round(self.ndcg_at_10, 4),
            "count": self.count,
            "by_language": {
                lang: {k: round(v, 4) if isinstance(v, float) else v for k, v in vals.items()}
                for lang, vals in self.by_language.items()
            },
        }


def compute_retrieval_metrics(
    results: list[dict[str, Any]],
) -> RetrievalMetrics:
    """Aggregate per-question retrieval results.

    Each item: ``{"retrieved": [{doc_id, page}, ...], "gold": [...], "language": "ne"}``.
    """
    if not results:
        return RetrievalMetrics()

    totals = {"recall_at_5": 0.0, "recall_at_10": 0.0, "mrr": 0.0, "ndcg_at_10": 0.0}
    lang_totals: dict[str, dict[str, float]] = {}

    for item in results:
        retrieved = item.get("retrieved", [])
        gold = item.get("gold", [])
        language = str(item.get("language", "unknown"))

        values = {
            "recall_at_5": recall_at_k(retrieved, gold, 5),
            "recall_at_10": recall_at_k(retrieved, gold, 10),
            "mrr": reciprocal_rank(retrieved, gold),
            "ndcg_at_10": ndcg_at_k(retrieved, gold, 10),
        }
        for key, value in values.items():
            totals[key] += value
            bucket = lang_totals.setdefault(language, dict.fromkeys(totals, 0.0) | {"count": 0.0})
            bucket[key] += value
        lang_totals[language]["count"] += 1

    n = len(results)
    by_language: dict[str, dict[str, float]] = {}
    for lang, bucket in lang_totals.items():
        count = int(bucket["count"])
        by_language[lang] = {
            k: (v / count if count else 0.0) for k, v in bucket.items() if k != "count"
        }
        by_language[lang]["count"] = float(count)

    return RetrievalMetrics(
        recall_at_5=totals["recall_at_5"] / n,
        recall_at_10=totals["recall_at_10"] / n,
        mrr=totals["mrr"] / n,
        ndcg_at_10=totals["ndcg_at_10"] / n,
        count=n,
        by_language=by_language,
    )
