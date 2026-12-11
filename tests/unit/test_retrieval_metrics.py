"""Unit tests for retrieval metrics (recall@k, MRR, nDCG)."""

from __future__ import annotations

from nepal_law_rag.evals.retrieval_metrics import (
    compute_retrieval_metrics,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)

GOLD = [{"doc_id": "act_a", "page": 10}, {"doc_id": "act_b", "page": 3}]


def test_recall_perfect_order() -> None:
    retrieved = [
        {"doc_id": "act_a", "page": 10},
        {"doc_id": "act_b", "page": 3},
        {"doc_id": "act_c", "page": 1},
    ]
    assert recall_at_k(retrieved, GOLD, 5) == 1.0


def test_recall_partial() -> None:
    retrieved = [
        {"doc_id": "act_c", "page": 1},
        {"doc_id": "act_a", "page": 10},
        {"doc_id": "act_d", "page": 9},
    ]
    # 1 of 2 gold items found.
    assert abs(recall_at_k(retrieved, GOLD, 5) - 0.5) < 1e-9


def test_recall_wrong_page_does_not_count() -> None:
    retrieved = [{"doc_id": "act_a", "page": 99}]
    assert recall_at_k(retrieved, GOLD, 5) == 0.0


def test_recall_at_k_respects_k() -> None:
    retrieved = [
        {"doc_id": "act_c", "page": 1},
        {"doc_id": "act_d", "page": 2},
        {"doc_id": "act_a", "page": 10},
    ]
    assert recall_at_k(retrieved, GOLD, 2) == 0.0
    assert recall_at_k(retrieved, GOLD, 3) == 0.5


def test_recall_no_gold_returns_zero() -> None:
    assert recall_at_k([{"doc_id": "x", "page": 1}], [], 5) == 0.0


def test_mrr_first_hit_rank_one() -> None:
    retrieved = [{"doc_id": "act_a", "page": 10}, {"doc_id": "act_c", "page": 1}]
    assert reciprocal_rank(retrieved, GOLD) == 1.0


def test_mrr_third_hit() -> None:
    retrieved = [
        {"doc_id": "act_c", "page": 1},
        {"doc_id": "act_d", "page": 2},
        {"doc_id": "act_b", "page": 3},
    ]
    assert abs(reciprocal_rank(retrieved, GOLD) - 1 / 3) < 1e-9


def test_mrr_no_hit_is_zero() -> None:
    assert reciprocal_rank([{"doc_id": "zz", "page": 1}], GOLD) == 0.0


def test_ndcg_perfect() -> None:
    retrieved = [{"doc_id": "act_a", "page": 10}, {"doc_id": "act_b", "page": 3}]
    assert abs(ndcg_at_k(retrieved, GOLD, 10) - 1.0) < 1e-9


def test_ndcg_worse_order_is_lower() -> None:
    good = ndcg_at_k([{"doc_id": "act_a", "page": 10}, {"doc_id": "act_b", "page": 3}], GOLD, 10)
    bad = ndcg_at_k(
        [
            {"doc_id": "act_c", "page": 1},
            {"doc_id": "act_a", "page": 10},
            {"doc_id": "act_b", "page": 3},
        ],
        GOLD,
        10,
    )
    assert good > bad


def test_ndcg_no_hits_is_zero() -> None:
    assert ndcg_at_k([{"doc_id": "zz", "page": 1}], GOLD, 10) == 0.0


def test_ndcg_duplicate_chunks_do_not_exceed_one() -> None:
    # Regression: many chunks from one gold doc must not add unbounded gain.
    retrieved = [{"doc_id": "act_a", "page": 10} for _ in range(10)]
    assert ndcg_at_k(retrieved, GOLD, 10) <= 1.0


def test_ndcg_repeated_hits_count_gold_label_once() -> None:
    # Two chunks matching gold label (act_a, 10): only the first counts.
    one_hit = ndcg_at_k([{"doc_id": "act_a", "page": 10}], GOLD, 10)
    two_hits = ndcg_at_k(
        [{"doc_id": "act_a", "page": 10}, {"doc_id": "act_a", "page": 10}],
        GOLD,
        10,
    )
    assert abs(one_hit - two_hits) < 1e-9
    assert 0.0 < one_hit < 1.0


def test_compute_aggregates_and_splits_by_language() -> None:
    results = [
        {
            "retrieved": [{"doc_id": "act_a", "page": 10}],
            "gold": GOLD,
            "language": "ne",
        },
        {
            "retrieved": [
                {"doc_id": "zz", "page": 1},
                {"doc_id": "yy", "page": 2},
            ],
            "gold": GOLD,
            "language": "en",
        },
    ]
    metrics = compute_retrieval_metrics(results)
    assert metrics.count == 2
    assert 0.0 < metrics.recall_at_5 < 1.0
    # First item retrieved 1 of 2 gold sources.
    assert metrics.by_language["ne"]["recall_at_5"] == 0.5
    assert metrics.by_language["en"]["recall_at_5"] == 0.0
    assert metrics.by_language["ne"]["count"] == 1.0
    dumped = metrics.as_dict()
    assert dumped["mrr"] == metrics.mrr


def test_compute_empty_results() -> None:
    metrics = compute_retrieval_metrics([])
    assert metrics.count == 0
    assert metrics.mrr == 0.0
