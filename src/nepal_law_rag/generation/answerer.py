"""Answer generation: context building, citation validation, refusal path."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from nepal_law_rag.config import AppConfig
from nepal_law_rag.generation.llm import LLMClient, LLMResult
from nepal_law_rag.generation.prompts import REFUSAL_MARKERS, build_prompt, format_context
from nepal_law_rag.retrieval.hybrid import RetrievedChunk

logger = logging.getLogger(__name__)

# Matches "[Labour Act §15]" / "[नेपालको संविधान §47]" / "[Muluki Civil Code §5(2)]".
CITATION_RE = re.compile(r"\[([^\[\]]+?)\s*§\s*([^\[\]]+?)\]")


@dataclass
class Citation:
    """A validated citation tied back to a retrieved chunk."""

    chunk_id: str
    label: str  # e.g. "Labour Act §15"
    law_name: str
    section_number: str | None
    page: int | None
    source_url: str
    snippet: str
    score: float
    language: str
    part: str | None = None
    chapter: str | None = None
    law_name_en: str | None = None


@dataclass
class AnswerResult:
    """Generated answer plus validation metadata."""

    answer: str
    citations: list[Citation] = field(default_factory=list)
    refused: bool = False
    dropped_citations: list[str] = field(default_factory=list)
    usage: LLMResult | None = None


def parse_citations(text: str) -> list[tuple[str, str]]:
    """Extract ``(law_name, section)`` pairs from inline citation tags."""
    return [(m.group(1).strip(), m.group(2).strip()) for m in CITATION_RE.finditer(text)]


def _normalize(value: str) -> str:
    """Lowercase and strip punctuation/whitespace for tolerant label matching."""
    return re.sub(r"[\s\-–—.,()'\"`]+", "", value.lower())


def _chunk_label(chunk: RetrievedChunk) -> str:
    law = chunk.law_name or str(chunk.payload.get("law_name_en") or "Unknown")
    section = chunk.section_number
    return f"{law} §{section}" if section else law


def validate_citations(
    answer: str,
    retrieved: list[RetrievedChunk],
) -> tuple[list[Citation], list[str]]:
    """Keep only citations whose label matches a retrieved chunk.

    Returns ``(kept, dropped_labels)``. A citation is kept when its law+section
    matches a retrieved chunk; unmatched citations are removed from the answer.
    """
    by_label: dict[str, RetrievedChunk] = {}
    for chunk in retrieved:
        by_label[_normalize(_chunk_label(chunk))] = chunk
        # Also index law-only labels for citations that omit a section.
        by_label.setdefault(_normalize(chunk.law_name), chunk)

    kept: list[Citation] = []
    dropped: list[str] = []
    seen: set[str] = set()

    for law, section in parse_citations(answer):
        label = f"{law} §{section}"
        key = _normalize(label)
        matched = by_label.get(key)
        if matched is None:
            # Try law-only match when the retrieved chunk has no section.
            candidate = by_label.get(_normalize(law))
            if candidate is None or candidate.section_number is not None:
                dropped.append(label)
                continue
            matched = candidate
        if matched.chunk_id in seen:
            continue
        seen.add(matched.chunk_id)
        kept.append(
            Citation(
                chunk_id=matched.chunk_id,
                label=label,
                law_name=matched.law_name,
                section_number=matched.section_number,
                page=matched.page,
                source_url=str(matched.payload.get("source_url", "")),
                snippet=matched.text[:300],
                score=matched.score,
                language=str(matched.payload.get("language", "")),
                part=_opt_str(matched.payload.get("part")),
                chapter=_opt_str(matched.payload.get("chapter")),
                law_name_en=_opt_str(matched.payload.get("law_name_en")),
            )
        )
    return kept, dropped


def _opt_str(value: object) -> str | None:
    return str(value) if value is not None else None


def strip_invalid_citations(answer: str, dropped: list[str]) -> str:
    """Remove invalid citation tags from the answer text."""
    for label in dropped:
        law, _, section = label.partition(" §")
        answer = answer.replace(f"[{law} §{section}]", "").replace(f"[{law}§{section}]", "")
    return re.sub(r"[ \t]{2,}", " ", answer).strip()


def _is_refusal(answer: str) -> bool:
    lowered = answer.strip().lower()
    return any(marker.lower() in lowered for marker in REFUSAL_MARKERS)


class Answerer:
    """Builds context, calls the LLM, validates citations, handles refusals."""

    def __init__(self, config: AppConfig, llm: LLMClient) -> None:
        self.config = config
        self.llm = llm

    def answer(
        self,
        question: str,
        language: str,
        retrieved: list[RetrievedChunk],
        on_token: Callable[[str], None] | None = None,
    ) -> AnswerResult:
        """Generate a grounded, cited answer for one question."""
        if not retrieved:
            return AnswerResult(answer=_refusal_text(language), refused=True)

        context = format_context(retrieved)
        prompt = build_prompt(context=context, question=question, language=language)
        if on_token is None:
            result = self.llm.generate(system=prompt.system, user=prompt.user)
        else:
            result = self.llm.generate_stream(prompt.system, prompt.user, on_token)

        text = result.text.strip()
        if not text or _is_refusal(text):
            return AnswerResult(answer=text or _refusal_text(language), refused=True, usage=result)

        citations, dropped = validate_citations(text, retrieved)
        cleaned = strip_invalid_citations(text, dropped)

        if dropped:
            logger.info("Dropped %d invalid citation(s): %s", len(dropped), ", ".join(dropped))

        return AnswerResult(
            answer=cleaned,
            citations=citations,
            refused=False,
            dropped_citations=dropped,
            usage=result,
        )


def _refusal_text(language: str) -> str:
    return REFUSAL_MARKERS[1] if language == "ne" else REFUSAL_MARKERS[0]
