"""Unit tests for prompt construction and the answerer's refusal path."""

from __future__ import annotations

from nepal_law_rag.config import AppConfig, LLMConfig, RetrievalConfig
from nepal_law_rag.generation.answerer import Answerer
from nepal_law_rag.generation.llm import FakeLLMClient
from nepal_law_rag.generation.prompts import (
    PROMPT_VERSION,
    REFUSAL_MARKER_EN,
    REFUSAL_MARKER_NE,
    build_prompt,
    format_context,
)
from nepal_law_rag.retrieval.hybrid import RetrievedChunk


def _chunk(
    chunk_id: str = "c1", law: str = "Labour Act", section: str | None = "49"
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text="Workers are entitled to annual leave.",
        score=0.9,
        payload={
            "doc_id": chunk_id,
            "law_name": law,
            "section_number": section,
            "page": 12,
            "language": "en",
            "source_url": "https://example.org/labour.pdf",
        },
    )


def test_prompt_carries_version_and_language() -> None:
    prompt = build_prompt(context="CTX", question="के हो?", language="ne")
    assert prompt.version == PROMPT_VERSION
    assert "के हो?" in prompt.user
    assert "(ne)" in prompt.user
    assert "CONTEXT" in prompt.user


def test_format_context_includes_law_section_page() -> None:
    context = format_context([_chunk()])
    assert "[Labour Act §49, p.12]" in context
    assert "annual leave" in context


def test_format_context_empty() -> None:
    assert format_context([]) == "(no context)"


def test_answerer_returns_cited_answer() -> None:
    config = AppConfig(llm=LLMConfig(model="test-model"))
    llm = FakeLLMClient(config.llm, canned="Annual leave is allowed [Labour Act §49].")
    answerer = Answerer(config, llm)

    result = answerer.answer("How much leave?", "en", [_chunk()])
    assert result.refused is False
    assert "[Labour Act §49]" in result.answer
    assert len(result.citations) == 1
    assert result.citations[0].page == 12
    assert result.usage is not None
    assert result.usage.total_tokens == 150


def test_answerer_refuses_when_no_context() -> None:
    config = AppConfig(llm=LLMConfig(model="test-model"))
    llm = FakeLLMClient(config.llm)
    answerer = Answerer(config, llm)

    result = answerer.answer("Anything?", "en", [])
    assert result.refused is True
    assert result.answer == REFUSAL_MARKER_EN
    assert llm.calls == []  # no LLM call wasted on empty context


def test_answerer_refusal_language_matches_question() -> None:
    config = AppConfig(llm=LLMConfig(model="test-model"))
    llm = FakeLLMClient(config.llm, canned=REFUSAL_MARKER_NE)
    answerer = Answerer(config, llm)

    result = answerer.answer("प्रश्न?", "ne", [_chunk()])
    assert result.refused is True
    assert result.answer == REFUSAL_MARKER_NE


def test_answerer_drops_hallucinated_citation() -> None:
    config = AppConfig(llm=LLMConfig(model="test-model"))
    llm = FakeLLMClient(
        config.llm,
        canned="Claim [Income Tax Act §99] and correct [Labour Act §49].",
    )
    answerer = Answerer(config, llm)

    result = answerer.answer("Q?", "en", [_chunk()])
    assert result.dropped_citations == ["Income Tax Act §99"]
    assert "[Income Tax Act §99]" not in result.answer
    assert "[Labour Act §49]" in result.answer
    assert len(result.citations) == 1


def test_retrieval_mode_from_experiment_config() -> None:
    from nepal_law_rag.config import load_config

    cfg = load_config("hybrid_rerank")
    assert isinstance(cfg.retrieval, RetrievalConfig)
    assert cfg.retrieval.top_k == 30
    assert cfg.retrieval.rerank_top_k == 5
