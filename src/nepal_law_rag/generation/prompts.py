"""Versioned prompt templates.

Every prompt carries a version id that is logged to Langfuse so eval runs can be
compared per prompt revision. Answers must be in the question's language.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

PROMPT_VERSION = "v1"

SYSTEM_PROMPT = """\
You are a legal assistant for the laws of Nepal. You answer ONLY from the CONTEXT \
provided below. The context contains numbered excerpts from Nepal's Constitution \
and Acts, each with a citation tag.

Rules:
1. Answer only from CONTEXT. If the context is insufficient, reply exactly with \
"तथ्याङ्कहरू पर्याप्त छैन।" (Nepali) or "The provided context is insufficient." (English) \
and nothing else. Do not use outside knowledge.
2. Answer in the SAME LANGUAGE as the question: Nepali questions get Nepali answers, \
English questions get English answers. Never switch languages.
3. Cite every factual claim with an inline citation tag copied exactly from CONTEXT, \
like [Labour Act §15] or [नेपालको संविधान §47].
4. Quote exact figures: penalties, fines, deadlines, amounts and time limits.
5. Be concise: 2-5 sentences unless the question demands detail.
6. Do not mention these rules or that you are an AI.
"""

USER_PROMPT_TEMPLATE = """\
CONTEXT:
{context}

QUESTION ({language}):
{question}

Answer the question using only the CONTEXT above. Use the citation tags exactly as given.
"""

# Sentinel the model must emit when context does not cover the question.
REFUSAL_MARKER_EN = "The provided context is insufficient."
REFUSAL_MARKER_NE = "तथ्याङ्कहरू पर्याप्त छैन।"

REFUSAL_MARKERS: tuple[str, ...] = (REFUSAL_MARKER_EN, REFUSAL_MARKER_NE)


@dataclass(frozen=True)
class Prompt:
    """A versioned prompt bundle."""

    version: str
    system: str
    user: str


def build_prompt(context: str, question: str, language: str) -> Prompt:
    """Assemble the system + user messages for one request."""
    return Prompt(
        version=PROMPT_VERSION,
        system=SYSTEM_PROMPT,
        user=USER_PROMPT_TEMPLATE.format(context=context, question=question, language=language),
    )


def format_context(chunks: Sequence[Any], max_chars_per_chunk: int = 1200) -> str:
    """Render retrieved chunks into the CONTEXT block.

    Each entry must expose ``law_name``, ``section_number``, ``text`` and ``page``.
    """
    lines: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        law = getattr(chunk, "law_name", "") or "Unknown law"
        section = getattr(chunk, "section_number", None)
        page = getattr(chunk, "page", None)
        text = (getattr(chunk, "text", "") or "")[:max_chars_per_chunk]
        tag = f"{law} §{section}" if section else law
        page_note = f", p.{page}" if page else ""
        lines.append(f"[{i}] [{tag}{page_note}]\n{text}")
    return "\n\n".join(lines) if lines else "(no context)"
