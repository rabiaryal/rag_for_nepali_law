"""Text cleaning: Devanagari normalization, header/footer stripping, whitespace."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

# Combining marks that appear as spacing characters in legacy fonts.
_DEVANAGARI_SIGNS = {
    "\u093c": "",  # nukta
    "\u0941": "\u0941",
}

# Legacy font manglings seen in older Nepal Law Commission PDFs: the matra
# (vowel sign) is emitted as an independent glyph or a Latin lookalike.
_LEGACY_REPLACEMENTS: dict[str, str] = {
    "\uf02d": "ा",  # private-use matra aa
    "\uf02e": "ि",
    "\uf02f": "ी",
    "\uf030": "ु",
    "\uf031": "ू",
    "\uf032": "े",
    "\uf033": "ै",
    "\uf034": "ो",
    "\uf035": "ौ",
    "µ": "ु",
    "ऱ": "र",
}

# Common header/footer lines: page numbers, repeated document titles.
_PAGE_NUMBER_RE = re.compile(r"^\s*(page\s*)?\d+(\s*/\s*\d+)?\s*$", re.IGNORECASE)
_NEPALI_DIGIT_PAGE_RE = re.compile(r"^\s*[०-९]+\s*$")

_REPEATED_LINE_MIN_OCCURRENCES = 5


def normalize_unicode(text: str) -> str:
    """NFC-normalize and repair legacy-font Devanagari manglings."""
    text = unicodedata.normalize("NFC", text)
    for bad, good in _LEGACY_REPLACEMENTS.items():
        text = text.replace(bad, good)
    for bad, good in _DEVANAGARI_SIGNS.items():
        text = text.replace(bad, good)
    # Drop zero-width and BOM characters that break tokenizers.
    text = re.sub(r"[​‌‍﻿]", "", text)
    return unicodedata.normalize("NFC", text)


def _normalize_for_match(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip().lower()


def detect_repeated_lines(
    pages_text: list[str], min_occurrences: int = _REPEATED_LINE_MIN_OCCURRENCES
) -> set[str]:
    """Find lines that repeat across pages (running headers/footers).

    A line qualifies when it appears on at least ``min_occurrences`` distinct pages.
    Page numbers are always treated as headers/footers.
    """
    per_page: list[set[str]] = []
    for text in pages_text:
        lines = {_normalize_for_match(ln) for ln in text.splitlines() if ln.strip()}
        per_page.append(lines)

    counts: Counter[str] = Counter()
    for lines in per_page:
        for line in lines:
            counts[line] += 1

    repeated = {line for line, n in counts.items() if n >= min_occurrences}
    # Page numbers are dropped regardless of frequency.
    for lines in per_page:
        for line in lines:
            if _PAGE_NUMBER_RE.match(line) or _NEPALI_DIGIT_PAGE_RE.match(line):
                repeated.add(line)
    return repeated


def strip_headers_footers(
    pages_text: list[str], min_occurrences: int = _REPEATED_LINE_MIN_OCCURRENCES
) -> list[str]:
    """Remove repeated header/footer lines from every page."""
    repeated = detect_repeated_lines(pages_text, min_occurrences)
    cleaned: list[str] = []
    for text in pages_text:
        kept: list[str] = []
        for line in text.splitlines():
            norm = _normalize_for_match(line)
            if norm in repeated:
                continue
            if _PAGE_NUMBER_RE.match(line) or _NEPALI_DIGIT_PAGE_RE.match(line):
                continue
            kept.append(line)
        cleaned.append("\n".join(kept))
    return cleaned


def collapse_whitespace(text: str) -> str:
    """Normalize whitespace without touching Devanagari combining marks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_text(text: str) -> str:
    """Full cleaning pipeline for a single block of text."""
    text = normalize_unicode(text)
    text = collapse_whitespace(text)
    return text


def is_header_footer_line(line: str) -> bool:
    """True for standalone page numbers (Latin or Devanagari digits)."""
    stripped = line.strip()
    return bool(_PAGE_NUMBER_RE.match(stripped) or _NEPALI_DIGIT_PAGE_RE.match(stripped))
