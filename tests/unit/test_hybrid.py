"""Unit tests for RRF fusion and metadata filters."""

from __future__ import annotations

from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

from nepal_law_rag.retrieval.hybrid import build_filter, reciprocal_rank_fusion


def test_rrf_prefers_items_ranked_high_in_both_lists() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "d"]], k=60)
    ids = [item_id for item_id, _ in fused]
    assert ids[0] == "b"  # rank 2 + rank 1 beats rank 1 + rank 3


def test_rrf_single_list_is_rank_order() -> None:
    fused = reciprocal_rank_fusion([["x", "y", "z"]], k=60)
    assert [i for i, _ in fused] == ["x", "y", "z"]


def test_rrf_scores_are_monotonic_in_rank() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"]], k=60)
    scores = [s for _, s in fused]
    assert scores == sorted(scores, reverse=True)


def test_rrf_weights_shift_ranking() -> None:
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "a"]], k=60, weights=[1.0, 3.0])
    # Second list is weighted 3x, its top item wins.
    assert fused[0][0] == "b"


def test_rrf_empty_input() -> None:
    assert reciprocal_rank_fusion([], k=60) == []
    assert reciprocal_rank_fusion([[], []], k=60) == []


def test_build_filter_none_for_empty() -> None:
    assert build_filter(None) is None
    assert build_filter({}) is None


def test_build_filter_scalar_equality() -> None:
    result = build_filter({"language": "ne"})
    assert isinstance(result, Filter)
    assert len(result.must) == 1
    condition = result.must[0]
    assert isinstance(condition, FieldCondition)
    assert condition.key == "language"
    assert isinstance(condition.match, MatchValue)
    assert condition.match.value == "ne"


def test_build_filter_list_becomes_match_any() -> None:
    result = build_filter({"law_name": ["Labour Act", "Consumer Act"]})
    assert result is not None
    condition = result.must[0]
    assert isinstance(condition.match, MatchAny)
    assert condition.match.any == ["Labour Act", "Consumer Act"]


def test_build_filter_multiple_keys_are_anded() -> None:
    result = build_filter({"language": "en", "year": 2017})
    assert result is not None
    assert len(result.must) == 2
