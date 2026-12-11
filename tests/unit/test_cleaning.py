"""Unit tests for text cleaning (Devanagari normalization, header/footer strip)."""

from __future__ import annotations

from nepal_law_rag.ingestion.cleaning import (
    clean_text,
    collapse_whitespace,
    detect_repeated_lines,
    is_header_footer_line,
    normalize_unicode,
    strip_headers_footers,
)


def test_nfc_normalization_composes_conjuncts() -> None:
    """NFC composes base + nukta into a single precomposed character."""
    decomposed = "क\u093c"  # क + nukta (decomposed form)
    composed = normalize_unicode(decomposed)
    assert composed == "क"  # NFC form


def test_normalize_drops_zero_width_chars() -> None:
    text = "नेपाल​सरकार‍राज्य"
    cleaned = normalize_unicode(text)
    assert "​" not in cleaned
    assert "‍" not in cleaned
    assert cleaned == "नेपालसरकारराज्य"


def test_normalize_fixes_private_use_matra() -> None:
    """Legacy fonts emit the aa-matra as a private-use glyph."""
    mangled = "न\uf02dp"  # PUA matra-aa between न and प
    fixed = normalize_unicode(mangled)
    assert "ा" in fixed
    assert "\uf02d" not in fixed


def test_collapse_whitespace_preserves_devanagari() -> None:
    text = "नेपाल   को  संविधान\n\n\nअनुसार"
    out = collapse_whitespace(text)
    assert "  " not in out
    assert "\n\n\n" not in out
    assert "संविधान" in out


def test_page_number_detection() -> None:
    assert is_header_footer_line("12")
    assert is_header_footer_line("12 / 45")
    assert is_header_footer_line("Page 3")
    assert is_header_footer_line("१२")  # Devanagari digits
    assert not is_header_footer_line("धारा १२ मजदुरी")


def test_detect_repeated_lines_across_pages() -> None:
    pages = [
        "नेपाल सरकार\nश्रम संहिता २०७४\n\nधारा १\nपहिलो खण्ड\n\nPage 1",
        "नेपाल सरकार\nश्रम संहिता २०७४\n\nधारा २\nदोस्रो खण्ड\n\nPage 2",
        "नेपाल सरकार\nश्रम संहिता २०७४\n\nधारा ३\nतेस्रो खण्ड\n\nPage 3",
        "नेपाल सरकार\nश्रम संहिता २०७४\n\nधारा ४\nचौथो खण्ड\n\nPage 4",
        "नेपाल सरकार\nश्रम संहिता २०७४\n\nधारा ५\nपाँचौं खण्ड\n\nPage 5",
    ]
    repeated = detect_repeated_lines(pages, min_occurrences=5)
    assert "नेपाल सरकार" in repeated
    assert "श्रम संहिता २०७४" in repeated
    # Unique body text must not be treated as a header.
    assert "पहिलो खण्ड" not in repeated


def test_strip_headers_footers_removes_running_head() -> None:
    pages = [
        "नेपाल सरकार\nश्रम संहिता\n\nधारा १\nनियम एक\n\n1",
        "नेपाल सरकार\nश्रम संहिता\n\nधारा २\nनियम दुई\n\n2",
        "नेपाल सरकार\nश्रम संहिता\n\nधारा ३\nनियम तीन\n\n3",
        "नेपाल सरकार\nश्रम संहिता\n\nधारा ४\nनियम चार\n\n4",
        "नेपाल सरकार\nश्रम संहिता\n\nधारा ५\nनियम पाँच\n\n5",
    ]
    cleaned = strip_headers_footers(pages, min_occurrences=5)
    assert all("नेपाल सरकार" not in p for p in cleaned)
    assert "नियम एक" in cleaned[0]
    assert cleaned[0].strip().splitlines()[-1] != "1"


def test_clean_text_end_to_end() -> None:
    raw = "धारा  १५\r\n\n\nमजदुरी   तोक्ने  \n"
    out = clean_text(raw)
    assert "\r" not in out
    assert "  " not in out
    assert out.startswith("धारा १५")
