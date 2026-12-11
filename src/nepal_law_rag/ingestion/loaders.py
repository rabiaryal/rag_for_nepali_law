"""PDF loading: PyMuPDF text extraction with a Tesseract OCR fallback."""

from __future__ import annotations

import json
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


def _ocr_page(
    pdf_path: Path,
    page_index: int,
    lang: str = OCR_LANGUAGES,
    dpi: int = OCR_DPI,
    config: str = "",
) -> str:
    """Rasterize one page and run Tesseract."""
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
            pixmap = page.get_pixmap(dpi=dpi)
            image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        return str(pytesseract.image_to_string(image, lang=lang, config=config))
    except Exception as exc:
        logger.warning("OCR failed for %s page %d: %s", pdf_path.name, page_index + 1, exc)
        return ""


def load_ocr_cache(cache_path: Path) -> list[str] | None:
    """Page texts written by ``scripts/ocr_pdfs.py``, or None if not generated."""
    if not cache_path.exists():
        return None
    data = json.loads(cache_path.read_text(encoding="utf-8"))
    return [str(page) for page in data]


def load_pdf(
    path: Path | str,
    meta: DocumentMeta,
    ocr_fallback: bool = True,
    force_ocr: bool = False,
    ocr_cache_dir: Path | None = None,
) -> RawDocument:
    """Parse a PDF into pages.

    By default the PDF text layer is used and only near-empty pages are OCR'd.
    ``force_ocr`` ignores the text layer on every page: needed for PDFs set in
    legacy fonts (Preeti, Himali) or with broken Unicode maps, where the text
    layer is long but wrong. Pre-computed OCR in ``ocr_cache_dir`` is used if present.
    """
    import fitz  # PyMuPDF

    pdf_path = Path(path)
    pages: list[Page] = []

    if force_ocr:
        cached = load_ocr_cache(ocr_cache_dir / f"{pdf_path.stem}.json") if ocr_cache_dir else None
        if cached is None:
            with fitz.open(pdf_path) as doc:
                cached = [
                    _ocr_page(pdf_path, i, lang="nep", dpi=300, config="--psm 6")
                    for i in range(doc.page_count)
                ]
        if not any(text.strip() for text in cached):
            raise RuntimeError(f"OCR produced no text for {pdf_path.name}; is Tesseract installed?")
        pages = [Page(page_number=i, text=t, ocr_used=True) for i, t in enumerate(cached, start=1)]
        logger.info("Loaded %s: %d pages (all OCR'd)", pdf_path.name, len(pages))
        return RawDocument(meta=meta, pages=pages)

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
