"""Write dense + sparse vectors to a Qdrant collection (idempotent upserts)."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from nepal_law_rag.config import Settings
from nepal_law_rag.ingestion.models import Chunk
from nepal_law_rag.retrieval.client import get_qdrant
from nepal_law_rag.retrieval.embedder import Embedder, _token_id

logger = logging.getLogger(__name__)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


def collection_exists(client: QdrantClient, name: str) -> bool:
    return client.collection_exists(name)


def ensure_collection(client: QdrantClient, name: str, dimension: int) -> None:
    """Create the collection with named dense + sparse vectors if missing."""
    if collection_exists(client, name):
        return
    logger.info("Creating Qdrant collection %s (dim=%d)", name, dimension)
    client.create_collection(
        collection_name=name,
        vectors_config={
            DENSE_VECTOR_NAME: VectorParams(size=dimension, distance=Distance.COSINE),
        },
        sparse_vectors_config={
            SPARSE_VECTOR_NAME: SparseVectorParams(),
        },
    )


def _point(chunk: Chunk, dense: list[float], sparse: dict[str, float]) -> PointStruct:
    # Deterministic UUIDv5 from chunk_id => re-ingesting overwrites, never duplicates.
    point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"nepal-law-rag:{chunk.chunk_id}"))
    return PointStruct(
        id=point_id,
        vector={
            DENSE_VECTOR_NAME: dense,
            SPARSE_VECTOR_NAME: SparseVector(
                indices=[_token_id(k) for k in sparse],
                values=[float(v) for v in sparse.values()],
            ),
        },
        payload=chunk.payload(),
    )


def index_chunks(
    chunks: list[Chunk],
    embedder: Embedder,
    settings: Settings,
    batch_size: int = 32,
    contextual: bool = False,
) -> int:
    """Embed and upsert chunks. Idempotent: same chunk_id => same point id.

    ``contextual`` embeds each chunk together with its law/part/section header.
    """
    if not chunks:
        return 0

    client = get_qdrant(settings)
    ensure_collection(client, settings.qdrant_collection, embedder.dimension)

    written = 0
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        result = embedder.embed([c.embedding_text() if contextual else c.text for c in batch])
        points: list[PointStruct] = []
        for i, chunk in enumerate(batch):
            sparse = result.sparse[i] if i < len(result.sparse) else {}
            points.append(_point(chunk, result.dense[i].tolist(), sparse))
        _upsert_with_retry(client, settings.qdrant_collection, points)
        written += len(points)
        logger.info("Indexed %d/%d chunks", written, len(chunks))
    return written


def _with_retry(operation: Callable[[], object], label: str, attempts: int = 6) -> None:
    """Run a Qdrant write with backoff: the Docker VM occasionally drops us."""
    for attempt in range(attempts):
        try:
            operation()
            return
        except Exception as exc:
            if attempt == attempts - 1:
                raise
            delay = 2.0**attempt
            logger.warning(
                "%s failed (%s); retrying in %.1fs (%d/%d)",
                label,
                exc,
                delay,
                attempt + 1,
                attempts - 1,
            )
            time.sleep(delay)


def _upsert_with_retry(
    client: QdrantClient,
    collection: str,
    points: list[PointStruct],
    attempts: int = 6,
) -> None:
    """Upsert with backoff: Qdrant occasionally times out on long waits."""
    _with_retry(
        lambda: client.upsert(collection_name=collection, points=points, wait=True),
        "Upsert",
        attempts,
    )


def delete_doc(doc_id: str, settings: Settings) -> None:
    """Remove all chunks of a document (used before re-ingesting that doc)."""
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    client = get_qdrant(settings)
    if not collection_exists(client, settings.qdrant_collection):
        return  # nothing to delete yet (fresh collection)
    selector = Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))])
    _with_retry(
        lambda: client.delete(collection_name=settings.qdrant_collection, points_selector=selector),
        "Delete",
    )


def count_doc(doc_id: str, settings: Settings) -> int:
    """Number of indexed points belonging to ``doc_id`` (0 if collection missing)."""
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    client = get_qdrant(settings)
    if not collection_exists(client, settings.qdrant_collection):
        return 0
    selector = Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))])
    result = client.count(
        collection_name=settings.qdrant_collection, count_filter=selector, exact=True
    )
    return int(result.count)


def count_chunks(settings: Settings) -> int:
    client = get_qdrant(settings)
    if not collection_exists(client, settings.qdrant_collection):
        return 0
    info = client.get_collection(settings.qdrant_collection)
    return int(info.points_count or 0)


def collection_config_for(embedder: Embedder) -> dict[str, Any]:
    """Diagnostic helper: the vector config the collection should have."""
    return {
        DENSE_VECTOR_NAME: {"size": embedder.dimension, "distance": "Cosine"},
        SPARSE_VECTOR_NAME: {"index": True},
    }
