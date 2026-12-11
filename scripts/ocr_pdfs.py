"""OCR every page of every raw PDF with Tesseract (Nepali).

Writes data/ocr/<doc_id>.json (a list of page texts), which
``scripts/ingest.py --ocr`` picks up. Needs Tesseract with the ``nep`` pack;
the API Docker image already has it:

    docker compose cp scripts/ocr_pdfs.py api:/app/scripts/
    docker compose exec api python scripts/ocr_pdfs.py
"""

from __future__ import annotations

import json
import os
from multiprocessing import Pool
from pathlib import Path

os.environ["OMP_THREAD_LIMIT"] = "1"  # one thread per Tesseract; we parallelise by page

DATA = Path(__file__).resolve().parents[1] / "data"
DPI = 300
# Measured on 20 pages of the Constitution: "nep" + --psm 6 (one text block) found
# 35/36 section headings; the default "nep+eng" found 23/36 and produced English
# gibberish in place of some Nepali words.
LANG = "nep"
TESSERACT_CONFIG = "--psm 6"


def ocr_page(job: tuple[str, int]) -> str:
    import fitz
    import pytesseract
    from PIL import Image

    path, index = job
    with fitz.open(path) as doc:
        pix = doc[index].get_pixmap(dpi=DPI)
    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    return str(pytesseract.image_to_string(image, lang=LANG, config=TESSERACT_CONFIG))


def main() -> None:
    import fitz

    out_dir = DATA / "ocr"
    out_dir.mkdir(exist_ok=True)
    with Pool(4) as pool:
        for pdf in sorted((DATA / "raw").glob("*.pdf")):
            out = out_dir / f"{pdf.stem}.json"
            if out.exists():
                print(f"skip {pdf.stem} (already done)", flush=True)
                continue
            with fitz.open(pdf) as doc:
                jobs = [(str(pdf), i) for i in range(doc.page_count)]
            pages = pool.map(ocr_page, jobs)
            out.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
            print(f"done {pdf.stem}: {len(pages)} pages", flush=True)
    print("OCR complete", flush=True)


if __name__ == "__main__":
    main()
