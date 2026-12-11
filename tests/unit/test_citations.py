"""Unit tests for citation parsing and validation."""

from __future__ import annotations

from nepal_law_rag.generation.answerer import (
    parse_citations,
    strip_invalid_citations,
    validate_citations,
)
from nepal_law_rag.retrieval.hybrid import RetrievedChunk


def _chunk(
    chunk_id: str,
    law_name: str,
    section: str | None,
    page: int = 1,
    language: str = "en",
    text: str = "Body text.",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        score=0.9,
        payload={
            "doc_id": chunk_id,
            "law_name": law_name,
            "section_number": section,
            "page": page,
            "language": language,
            "source_url": "https://example.org/x.pdf",
        },
    )


def test_parse_citations_extracts_pairs() -> None:
    text = "Workers get leave [Labour Act §49]. Women get 98 days [Labour Act §57]."
    pairs = parse_citations(text)
    assert pairs == [("Labour Act", "49"), ("Labour Act", "57")]


def test_parse_citations_handles_devanagari() -> None:
    text = "संविधान अनुसार [नेपालको संविधान §47]।"
    pairs = parse_citations(text)
    assert pairs == [("नेपालको संविधान", "47")]


def test_parse_citations_no_citations() -> None:
    assert parse_citations("No citations here.") == []


def test_validate_keeps_matching_citations() -> None:
    retrieved = [_chunk("c1", "Labour Act", "49", page=12)]
    answer = "Annual leave is allowed [Labour Act §49]."
    kept, dropped = validate_citations(answer, retrieved)
    assert len(kept) == 1
    assert dropped == []
    assert kept[0].section_number == "49"
    assert kept[0].page == 12
    assert kept[0].source_url.endswith(".pdf")


def test_validate_drops_citation_not_in_retrieved_set() -> None:
    retrieved = [_chunk("c1", "Labour Act", "49")]
    answer = "Claim [Tax Act §99]."
    kept, dropped = validate_citations(answer, retrieved)
    assert kept == []
    assert dropped == ["Tax Act §99"]


def test_validate_drops_partial_fabrication() -> None:
    """A law that was retrieved but a section that wasn't must be dropped."""
    retrieved = [_chunk("c1", "Labour Act", "49")]
    answer = "Wrong section [Labour Act §777]."
    kept, dropped = validate_citations(answer, retrieved)
    assert kept == []
    assert dropped == ["Labour Act §777"]


def test_validate_deduplicates_repeated_citations() -> None:
    retrieved = [_chunk("c1", "Labour Act", "49")]
    answer = "Leave [Labour Act §49] and also [Labour Act §49]."
    kept, _ = validate_citations(answer, retrieved)
    assert len(kept) == 1


def test_strip_invalid_citations_cleans_answer() -> None:
    answer = "Right [Tax Act §99] and valid [Labour Act §49]."
    kept, dropped = validate_citations(answer, [_chunk("c1", "Labour Act", "49")])
    cleaned = strip_invalid_citations(answer, dropped)
    assert "[Tax Act §99]" not in cleaned
    assert "[Labour Act §49]" in cleaned
    assert kept


def test_citation_without_section_matches_law_only_chunk() -> None:
    retrieved = [_chunk("c1", "Labour Act", None)]
    answer = "General rule [Labour Act §1]."
    kept, dropped = validate_citations(answer, retrieved)
    assert len(kept) == 1
    assert dropped == []
