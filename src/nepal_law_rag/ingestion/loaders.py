"""PDF loading: PyMuPDF text extraction with a Tesseract OCR fallback."""

from __future__ import annotations

import logging
from pathlib import Path

from nepal_law_rag.ingestion.models import DocumentMeta, Page, RawDocument

logger = logging.getLogger(__name__)

# Pages with fewer extractable characters than this are treated as scans.
MIN_TEXT_CHARS_PER_PAGE = 40
OCR_LANGUAGES = "nep+eng"
OCR_DPI = 200


def detect_language(text: str) -> str:
    """Return ``ne`` when the text is predominantly Devanagari, else ``en``.

    Uses character-script ratios rather than `langdetect`, which is unreliable
    on short legal snippets.
    """
    if not text:
        return "en"
    devanagari = sum(1 for ch in text if "\u0900" <= ch <= "\u097f")
    latin = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    letters = devanagari + latin
    if letters == 0:
        return "en"
    return "ne" if devanagari / letters > 0.3 else "en"


def _ocr_page(pdf_path: Path, page_index: int) -> str:
    """Rasterize one page and run Tesseract with the Nepali+English pack."""
    try:
        import fitz  # PyMuPDF
        import pytesseract
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - environment dependent
        logger.warning("OCR dependencies missing (%s); skipping OCR", exc)
        return ""

    try:
        with fitz.open(pdf_path) as doc:
            page = doc[page_index]
            pixmap = page.get_pixmap(dpi=OCR_DPI)
            image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        return str(pytesseract.image_to_string(image, lang=OCR_LANGUAGES))
    except Exception as exc:
        logger.warning("OCR failed for %s page %d: %s", pdf_path.name, page_index + 1, exc)
        return ""


def load_pdf(path: Path | str, meta: DocumentMeta, ocr_fallback: bool = True) -> RawDocument:
    """Parse a PDF into pages, OCR-ing pages with too little extractable text."""
    import fitz  # PyMuPDF

    pdf_path = Path(path)
    pages: list[Page] = []

    with fitz.open(pdf_path) as doc:
        for index in range(doc.page_count):
            text = doc[index].get_text("text") or ""
            ocr_used = False
            if ocr_fallback and len(text.strip()) < MIN_TEXT_CHARS_PER_PAGE:
                ocr_text = _ocr_page(pdf_path, index)
                if len(ocr_text.strip()) > len(text.strip()):
                    text = ocr_text
                    ocr_used = True
            pages.append(Page(page_number=index + 1, text=text, ocr_used=ocr_used))

    logger.info(
        "Loaded %s: %d pages (%d OCR'd)", pdf_path.name, len(pages), sum(p.ocr_used for p in pages)
    )
    return RawDocument(meta=meta, pages=pages)
