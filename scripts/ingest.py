"""Parse downloaded PDFs, chunk them, and index into Qdrant.

Idempotent: chunk ids are deterministic, so re-running overwrites instead of
duplicating. Use --recreate to drop and rebuild the collection.

Usage:
    python scripts/ingest.py [--recreate] [--limit 5]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("ingest")

# Allow running as a plain script without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nepal_law_rag.config import PROJECT_ROOT, load_config
from nepal_law_rag.ingestion.chunking import chunk_document
from nepal_law_rag.ingestion.indexer import count_chunks, count_doc, delete_doc, index_chunks
from nepal_law_rag.ingestion.loaders import load_pdf
from nepal_law_rag.ingestion.models import DocumentMeta
from nepal_law_rag.retrieval.client import get_qdrant

RAW_DIR = PROJECT_ROOT / "data" / "raw"
MANIFEST_PATH = RAW_DIR / "manifest.json"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OCR_DIR = PROJECT_ROOT / "data" / "ocr"


def _load_manifest() -> list[dict[str, object]]:
    if not MANIFEST_PATH.exists():
        logger.error("No manifest at %s — run scripts/download_docs.py first", MANIFEST_PATH)
        return []
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def ingest(
    recreate: bool = False, limit: int | None = None, ocr: bool = False, context: bool = False
) -> int:
    """Ingest all manifested PDFs; returns number of chunks indexed."""
    config = load_config()
    settings = config.settings

    if recreate:
        client = get_qdrant(settings)
        if client.collection_exists(settings.qdrant_collection):
            client.delete_collection(settings.qdrant_collection)
            logger.info("Dropped collection %s", settings.qdrant_collection)

    records = _load_manifest()
    if limit:
        records = records[:limit]
    if not records:
        return 0

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    total = 0

    for record in records:
        doc_id = str(record["doc_id"])
        file_path = PROJECT_ROOT / str(record["file_path"]).replace("\\", "/")
        if not file_path.exists():
            logger.warning("Missing file for %s: %s", doc_id, file_path)
            continue

        meta = DocumentMeta(
            doc_id=doc_id,
            law_name=str(record["law_name"]),
            law_name_en=str(record.get("law_name_en") or ""),
            year=int(record.get("year") or 0) or None,
            language=str(record["language"]),
            source_url=str(record["source_url"]),
            file_path=str(file_path),
            is_translation=str(record["language"]) == "en",
        )

        logger.info("Parsing %s (%s)", doc_id, meta.language)
        doc = load_pdf(file_path, meta, force_ocr=ocr, ocr_cache_dir=OCR_DIR)
        chunks = chunk_document(doc, config.chunking)

        # Persist parsed+chunked output for inspection (always refreshed).
        out_path = PROCESSED_DIR / f"{doc_id}.jsonl"
        with out_path.open("w", encoding="utf-8") as fh:
            for chunk in chunks:
                fh.write(chunk.model_dump_json() + "\n")

        # Resume support: skip docs whose points already match this chunking.
        # Use --recreate (or change chunking) to force a rebuild.
        if not recreate and chunks and count_doc(doc_id, settings) == len(chunks):
            logger.info(
                "Skipping %s: %d/%d points already indexed",
                doc_id,
                len(chunks),
                len(chunks),
            )
            continue

        # Idempotency: remove this doc's previous chunks before writing.
        delete_doc(doc_id, settings)

        written = index_chunks(chunks, get_embedder(config), settings, contextual=context)
        total += written
        logger.info("Indexed %s: %d chunks", doc_id, written)

    logger.info(
        "Ingest complete: %d chunks in collection (total points: %d)", total, count_chunks(settings)
    )
    return total


def get_embedder(config: object) -> object:
    from nepal_law_rag.retrieval.embedder import create_embedder

    settings = config.settings  # type: ignore[attr-defined]
    return create_embedder(settings.embedder_name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recreate", action="store_true", help="Drop and rebuild the collection")
    parser.add_argument("--limit", type=int, default=None, help="Ingest only the first N documents")
    parser.add_argument(
        "--ocr", action="store_true", help="Ignore the PDF text layer and OCR every page"
    )
    parser.add_argument(
        "--context",
        action="store_true",
        help="Embed each chunk with its law / part / section header",
    )
    args = parser.parse_args()
    ingest(recreate=args.recreate, limit=args.limit, ocr=args.ocr, context=args.context)


if __name__ == "__main__":
    main()
