"""Structure-aware chunking of legal texts.

Splits on Part / Chapter / Section boundaries so that a section is never split
unless it exceeds ``max_section_tokens``, in which case it is split with overlap.
Every chunk retains full provenance metadata for citations.
"""

from __future__ import annotations

import hashlib
import re

from nepal_law_rag.config import ChunkingConfig
from nepal_law_rag.ingestion.cleaning import clean_text, is_header_footer_line
from nepal_law_rag.ingestion.models import Chunk, Page, RawDocument, Section

# Section headers in English translations: "Section 5", "SECTION 5", "5. Right to..."
_EN_SECTION_RE = re.compile(
    r"^\s*(section|section)\s+(\d+[A-Za-z]?)\b[.:—\-]?\s*(.*)$", re.IGNORECASE
)
_EN_SECTION_NUM_RE = re.compile(r"^\s*(\d+[A-Za-z]?)\s*[.)]\s+\S")
_NE_SECTION_RE = re.compile(r"^\s*धारा\s*([०-९0-9]+[कखग]?)\s*[.:—\-]?\s*(.*)$")
_NE_PART_RE = re.compile(r"^\s*(भाग|खण्ड|अध्याय)\s*([०-९0-9A-Za-z]+)?\s*[.:—\-]?\s*(.*)$")
_EN_PART_RE = re.compile(
    r"^\s*(part|chapter|division)\s+([IVXLCDM]+|\d+|[A-Za-z]+)\s*[.:—\-]?\s*(.*)$",
    re.IGNORECASE,
)
# Nepali numerals for section numbers.
_NE_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def estimate_tokens(text: str) -> int:
    """Approximate token count.

    Devanagari averages ~1.5 characters/token for multilingual tokenizers,
    Latin ~4 chars/token. Blended estimate keeps chunk sizes in the 400-600
    token target for both languages.
    """
    if not text:
        return 0
    devanagari = sum(1 for ch in text if "\u0900" <= ch <= "\u097f")
    other = len(text) - devanagari
    return max(1, int(devanagari / 1.5 + other / 4))


def _normalize_section_number(raw: str) -> str:
    return raw.strip().translate(_NE_DIGITS)


def split_into_sections(pages: list[Page]) -> list[Section]:
    """Group page lines into sections, tracking the page each section starts on."""
    sections: list[Section] = []
    current = Section(text="", start_page=1, end_page=1)
    part: str | None = None
    chapter: str | None = None

    def flush() -> None:
        nonlocal current
        text = clean_text(current.text)
        if text.strip():
            current.text = text
            sections.append(current)
        current = Section(
            part=part,
            chapter=chapter,
            section_number=None,
            heading=None,
            text="",
            start_page=current.end_page,
            end_page=current.end_page,
        )

    for page in pages:
        for raw_line in page.text.splitlines():
            line = raw_line.rstrip()
            if is_header_footer_line(line):
                continue
            if not line.strip():
                # Preserve paragraph breaks (needed for splitting long sections).
                if current.text.strip():
                    current.text += "\n"
                continue

            part_match = _NE_PART_RE.match(line) or _EN_PART_RE.match(line)
            if part_match and len(line) < 120:
                label = part_match.group(1).strip().lower()
                num = (part_match.group(2) or "").strip()
                rest = (part_match.group(3) or "").strip()
                heading = f"{label} {num} {rest}".strip()
                if label in {"chapter", "अध्याय"}:
                    chapter = heading
                else:
                    part = heading
                    chapter = None
                continue

            ne_match = _NE_SECTION_RE.match(line) if len(line) < 160 else None
            en_match = _EN_SECTION_RE.match(line) if len(line) < 160 else None
            bare_match = _EN_SECTION_NUM_RE.match(line) if len(line) < 120 else None

            if ne_match or en_match or bare_match:
                flush()
                if ne_match:
                    num = _normalize_section_number(ne_match.group(1))
                    heading = (ne_match.group(2) or "").strip()
                elif en_match:
                    num = _normalize_section_number(en_match.group(2))
                    heading = (en_match.group(3) or "").strip()
                else:
                    num_match = bare_match
                    num = _normalize_section_number(num_match.group(1)) if num_match else None
                    heading = line.strip()
                current.part = part
                current.chapter = chapter
                current.section_number = num
                current.heading = heading or None
                current.start_page = page.page_number
                current.end_page = page.page_number
                current.text = heading  # header line consumed; body follows
                continue

            current.end_page = page.page_number
            current.text += "\n" + line

    flush()
    return sections


def _split_long_text(text: str, cfg: ChunkingConfig) -> list[tuple[str, int]]:
    """Split an over-long section on paragraph boundaries with overlap."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    pieces: list[tuple[str, int]] = []
    buffer: list[str] = []
    tokens = 0

    for para in paragraphs:
        para_tokens = estimate_tokens(para)
        if tokens + para_tokens > cfg.max_section_tokens and buffer:
            pieces.append(("\n\n".join(buffer), tokens))
            # Overlap: keep the tail of the previous piece.
            overlap: list[str] = []
            overlap_tokens = 0
            for prev in reversed(buffer):
                prev_tokens = estimate_tokens(prev)
                if overlap_tokens + prev_tokens > cfg.overlap_tokens:
                    break
                overlap.insert(0, prev)
                overlap_tokens += prev_tokens
            buffer = [*overlap, para]
            tokens = overlap_tokens + para_tokens
        else:
            buffer.append(para)
            tokens += para_tokens

    if buffer:
        pieces.append(("\n\n".join(buffer), tokens))
    return pieces


def chunk_document(doc: RawDocument, cfg: ChunkingConfig) -> list[Chunk]:
    """Chunk one parsed document into citation-ready pieces."""
    pages = [Page(page_number=p.page_number, text=p.text) for p in doc.pages]
    sections = split_into_sections(pages)

    chunks: list[Chunk] = []
    for sec_idx, section in enumerate(sections):
        text = clean_text(section.text)
        if not text:
            continue
        token_count = estimate_tokens(text)
        if token_count < cfg.min_tokens:
            continue

        if token_count > cfg.max_section_tokens:
            pieces = _split_long_text(text, cfg)
        else:
            pieces = [(text, token_count)]

        for idx, (piece_text, piece_tokens) in enumerate(pieces):
            # sec_idx disambiguates sections that share a start page and carry
            # no section number (e.g. back-to-back appendices).
            stable = f"{doc.meta.doc_id}:{sec_idx}:{section.start_page}:{idx}"
            chunk_id = hashlib.sha1(stable.encode("utf-8")).hexdigest()[:16]
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc.meta.doc_id,
                    law_name=doc.meta.law_name,
                    law_name_en=doc.meta.law_name_en,
                    part=section.part,
                    chapter=section.chapter,
                    section_number=section.section_number,
                    page=section.start_page,
                    language=doc.meta.language,
                    source_url=doc.meta.source_url,
                    year=doc.meta.year,
                    text=piece_text,
                    token_count=piece_tokens,
                )
            )
    return chunks
