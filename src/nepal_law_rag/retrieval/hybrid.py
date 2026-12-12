"""Dense + sparse retrieval fused with Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue, SparseVector

from nepal_law_rag.ingestion.indexer import DENSE_VECTOR_NAME, SPARSE_VECTOR_NAME
from nepal_law_rag.retrieval.embedder import Embedder, _token_id

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    """One candidate chunk with provenance and score."""

    chunk_id: str
    text: str
    score: float
    payload: dict[str, Any] = field(default_factory=dict)

    @property
    def law_name(self) -> str:
        return str(self.payload.get("law_name", ""))

    @property
    def section_number(self) -> str | None:
        value = self.payload.get("section_number")
        return str(value) if value is not None else None

    @property
    def page(self) -> int | None:
        value = self.payload.get("page")
        return int(value) if value is not None else None


def _to_chunk(hit: Any) -> RetrievedChunk:
    """Convert a Qdrant hit into a RetrievedChunk (payload may be None)."""
    payload: dict[str, Any] = dict(hit.payload or {})
    return RetrievedChunk(
        chunk_id=str(payload.get("chunk_id", hit.id)),
        text=str(payload.get("text", "")),
        score=float(hit.score),
        payload=payload,
    )


def build_filter(filters: dict[str, Any] | None) -> Filter | None:
    """Translate ``{field: value}`` metadata filters into a Qdrant filter.

    A list value becomes a match-any (in) condition; scalars become equality.
    """
    if not filters:
        return None
    conditions: list[Any] = []
    for key, value in filters.items():
        if isinstance(value, (list, tuple, set)):
            conditions.append(FieldCondition(key=key, match=MatchAny(any=[str(v) for v in value])))
        else:
            conditions.append(FieldCondition(key=key, match=MatchValue(value=value)))
    return Filter(must=conditions)


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse ranked id lists with weighted RRF: score = sum w_i / (k + rank_i)."""
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    scores: dict[str, float] = {}
    for weight, ids in zip(weights, ranked_lists, strict=False):
        for rank, item_id in enumerate(ids, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class HybridRetriever:
    """Runs dense and/or sparse searches against Qdrant and fuses the results."""

    def __init__(
        self,
        client: QdrantClient,
        collection: str,
        embedder: Embedder,
        rrf_k: int = 60,
        sparse_weight: float = 1.0,
    ) -> None:
        self.client = client
        self.collection = collection
        self.embedder = embedder
        self.rrf_k = rrf_k
        # Weight of the keyword (sparse) list in rank fusion, relative to dense = 1.0.
        self.sparse_weight = sparse_weight

    def _search_dense(
        self,
        query: str,
        fetch_k: int,
        qfilter: Filter | None,
        query_vector: list[float] | None = None,
    ) -> list[RetrievedChunk]:
        vector = (
            query_vector
            if query_vector is not None
            else self.embedder.embed([query]).dense[0].tolist()
        )
        hits = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            using=DENSE_VECTOR_NAME,
            limit=fetch_k,
            query_filter=qfilter,
            with_payload=True,
            with_vectors=False,
        ).points
        return [_to_chunk(h) for h in hits]

    def _search_sparse(
        self,
        query: str,
        fetch_k: int,
        qfilter: Filter | None,
        lexical: dict[str, float] | None = None,
    ) -> list[RetrievedChunk]:
        if lexical is None:
            lexical = self.embedder.embed([query]).sparse[0]
        if not lexical:
            return []
        indices = [_token_id(k) for k in lexical]
        values = [float(v) for v in lexical.values()]
        hits = self.client.query_points(
            collection_name=self.collection,
            query=SparseVector(indices=indices, values=values),
            using=SPARSE_VECTOR_NAME,
            limit=fetch_k,
            query_filter=qfilter,
            with_payload=True,
            with_vectors=False,
        ).points
        return [_to_chunk(h) for h in hits]

    def retrieve(
        self,
        query: str,
        mode: str = "hybrid",
        fetch_k: int = 40,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k chunks for ``query`` under the given mode."""
        qfilter = build_filter(filters)

        if mode == "dense":
            return self._search_dense(query, fetch_k, qfilter)[:top_k]
        if mode == "sparse":
            return self._search_sparse(query, fetch_k, qfilter)[:top_k]
        if mode != "hybrid":
            raise ValueError(f"Unknown retrieval mode: {mode!r}")

        # One model pass gives both the dense vector and the sparse weights.
        embedded = self.embedder.embed([query])
        dense = self._search_dense(query, fetch_k, qfilter, query_vector=embedded.dense[0].tolist())
        sparse = self._search_sparse(query, fetch_k, qfilter, lexical=embedded.sparse[0])

        fused = reciprocal_rank_fusion(
            [[c.chunk_id for c in dense], [c.chunk_id for c in sparse]],
            k=self.rrf_k,
            weights=[1.0, self.sparse_weight],
        )
        by_id = {c.chunk_id: c for c in dense}
        by_id.update({c.chunk_id: c for c in sparse})

        results: list[RetrievedChunk] = []
        for chunk_id, score in fused:
            chunk = by_id.get(chunk_id)
            if chunk is None:
                continue
            chunk.score = score
            results.append(chunk)
            if len(results) >= top_k:
                break
        return results
