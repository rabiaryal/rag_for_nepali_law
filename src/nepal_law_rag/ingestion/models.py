"""Shared data models for ingestion and retrieval."""

from __future__ import annotations

from pydantic import BaseModel, Field


class DocumentMeta(BaseModel):
    """Provenance for one source PDF (Nepali original or English translation)."""

    doc_id: str
    law_name: str
    law_name_en: str | None = None
    year: int | None = None
    language: str = "ne"  # ne | en
    source_url: str = ""
    file_path: str = ""
    is_translation: bool = False


class Page(BaseModel):
    """One extracted (or OCR'd) page of a PDF."""

    page_number: int
    text: str
    ocr_used: bool = False


class RawDocument(BaseModel):
    """A parsed PDF before cleaning/chunking."""

    meta: DocumentMeta
    pages: list[Page] = Field(default_factory=list)


class Section(BaseModel):
    """A legal section (or the preamble/whole text when no structure was found)."""

    part: str | None = None
    chapter: str | None = None
    section_number: str | None = None
    heading: str | None = None
    text: str
    start_page: int
    end_page: int


class Chunk(BaseModel):
    """One indexable chunk with full legal provenance."""

    chunk_id: str
    doc_id: str
    law_name: str
    law_name_en: str | None = None
    part: str | None = None
    chapter: str | None = None
    section_number: str | None = None
    page: int
    language: str
    source_url: str
    year: int | None = None
    text: str
    token_count: int = 0

    def embedding_text(self) -> str:
        """Text sent to the embedding model: the chunk plus where it sits in the law.

        A bare paragraph ("(२) कसैलाई पनि मृत्युदण्डको सजाय...") says nothing about which
        law or part it belongs to. Prepending the law name (Nepali and English), part,
        chapter and section number gives the model that context. The stored/displayed
        text is unchanged.
        """
        section = f"धारा {self.section_number}" if self.section_number else None
        header = " | ".join(
            x for x in (self.law_name, self.law_name_en, self.part, self.chapter, section) if x
        )
        return f"{header}\n{self.text}" if header else self.text

    def payload(self) -> dict[str, object]:
        """Qdrant payload (metadata used for filtering and citations)."""
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "law_name": self.law_name,
            "law_name_en": self.law_name_en,
            "part": self.part,
            "chapter": self.chapter,
            "section_number": self.section_number,
            "page": self.page,
            "language": self.language,
            "source_url": self.source_url,
            "year": self.year,
            "text": self.text,
            "token_count": self.token_count,
        }
