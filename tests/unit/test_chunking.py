"""Unit tests for structure-aware chunking."""

from __future__ import annotations

from nepal_law_rag.config import ChunkingConfig
from nepal_law_rag.ingestion.chunking import chunk_document, estimate_tokens, split_into_sections
from nepal_law_rag.ingestion.models import DocumentMeta, Page, RawDocument

CFG = ChunkingConfig(target_tokens=500, overlap_tokens=80, min_tokens=10, max_section_tokens=300)


def _doc(pages: list[str], language: str = "en") -> RawDocument:
    return RawDocument(
        meta=DocumentMeta(
            doc_id="test_act",
            law_name="Test Act",
            law_name_en="Test Act",
            year=2020,
            language=language,
            source_url="https://example.org/test.pdf",
        ),
        pages=[Page(page_number=i + 1, text=t) for i, t in enumerate(pages)],
    )


def test_estimate_tokens_counts_devanagari_more_dense() -> None:
    latin = "the quick brown fox jumps over the lazy dog"
    devanagari = "नेपालको संविधानमा मौलिक हकहरू वर्णन गरिएका छन्"
    assert estimate_tokens(latin) > 0
    # Same-length Devanagari yields more tokens than Latin.
    assert estimate_tokens(devanagari) > estimate_tokens(devanagari[: len(latin)])


def test_split_into_sections_finds_sections() -> None:
    pages = [
        Page(
            page_number=1,
            text="Test Act 2020\n\nSection 1: Short title\nThis Act may be cited as the Test Act.\n\n"
            "Section 2: Definitions\nIn this Act, unless the context otherwise requires...",
        )
    ]
    sections = split_into_sections(pages)
    numbers = [s.section_number for s in sections if s.section_number]
    assert "1" in numbers
    assert "2" in numbers


def test_nepali_section_headers_detected() -> None:
    pages = [
        Page(
            page_number=3,
            text="धारा १५: मजदुरी\nनियोग गर्नेले मजदुरी तोक्नुपर्छ।\n\nधारा १६: कामको समय\nदैनिक आठ घण्टा।",
        )
    ]
    sections = split_into_sections(pages)
    numbers = [s.section_number for s in sections if s.section_number]
    assert "15" in numbers  # Devanagari digits normalized to ASCII
    assert "16" in numbers
    # Section headers land on the page they appear on.
    assert sections[0].start_page == 3


def test_chunk_document_keeps_provenance() -> None:
    pages = [
        "Test Act 2020\n\nSection 1: Short title\nThis Act may be cited as the Test Act of 2020.\n\n"
        "Section 2: Commencement\nThis Act shall come into force on such date as the Government may appoint."
    ]
    chunks = chunk_document(_doc(pages), CFG)
    assert chunks
    for chunk in chunks:
        assert chunk.doc_id == "test_act"
        assert chunk.law_name == "Test Act"
        assert chunk.source_url == "https://example.org/test.pdf"
        assert chunk.language == "en"
        assert chunk.page >= 1
        assert chunk.chunk_id
        payload = chunk.payload()
        assert payload["doc_id"] == "test_act"
        assert "text" in payload


def test_long_section_is_split_with_metadata_preserved() -> None:
    body = "\n\n".join(
        f"Paragraph {i}: "
        + ("lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod. " * 6)
        for i in range(12)
    )
    pages = [f"Test Act\n\nSection 7: Long provision\n{body}"]
    chunks = chunk_document(_doc(pages), CFG)
    assert len(chunks) > 1, "a section exceeding max_section_tokens must be split"
    assert all(c.section_number == "7" for c in chunks)
    assert all(c.chunk_id for c in chunks)
    # Chunk ids must be unique.
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_min_tokens_filter_drops_tiny_sections() -> None:
    pages = ["Test Act\n\nSection 1: A\nx\n\nSection 2: B\n" + ("word " * 50)]
    cfg = ChunkingConfig(min_tokens=20, max_section_tokens=300, overlap_tokens=10)
    chunks = chunk_document(_doc(pages), cfg)
    assert all(c.token_count >= 20 for c in chunks)


def test_embedding_text_adds_law_and_section_context() -> None:
    from nepal_law_rag.ingestion.models import Chunk

    chunk = Chunk(
        chunk_id="c",
        doc_id="d",
        law_name="श्रम ऐन २०७४",
        law_name_en="Labour Act 2074",
        part="भाग १",
        section_number="28",
        page=3,
        language="ne",
        source_url="u",
        text="काम गर्ने समय",
    )
    embedded = chunk.embedding_text()
    assert embedded.startswith("श्रम ऐन २०७४ | Labour Act 2074 | भाग १ | धारा 28\n")
    assert embedded.endswith("काम गर्ने समय")
    assert chunk.text == "काम गर्ने समय"  # displayed text is untouched
