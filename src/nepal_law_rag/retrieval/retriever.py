"""Retrieval pipeline assembled from configuration."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from nepal_law_rag.config import AppConfig
from nepal_law_rag.retrieval.client import get_qdrant
from nepal_law_rag.retrieval.embedder import Embedder, create_embedder
from nepal_law_rag.retrieval.hybrid import HybridRetriever, RetrievedChunk
from nepal_law_rag.retrieval.reranker import Reranker, create_reranker

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Final context candidates plus timing for tracing."""

    chunks: list[RetrievedChunk] = field(default_factory=list)
    embed_ms: float = 0.0
    search_ms: float = 0.0
    rerank_ms: float = 0.0
    mode: str = "hybrid"
    reranked: bool = False

    @property
    def total_ms(self) -> float:
        return self.embed_ms + self.search_ms + self.rerank_ms

    @property
    def chunk_ids(self) -> list[str]:
        return [c.chunk_id for c in self.chunks]


class Retriever:
    """End-to-end retrieval: embed -> (dense|sparse|hybrid) search -> optional rerank."""

    def __init__(
        self,
        config: AppConfig,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        retriever: HybridRetriever | None = None,
    ) -> None:
        self.config = config
        self.embedder = embedder or create_embedder(config.settings.embedder_name)
        self.reranker = reranker or create_reranker(
            config.retrieval.rerank_enabled,
            config.settings.reranker_name,
            config.retrieval.rerank_max_length,
        )
        self._hybrid = retriever or HybridRetriever(
            client=get_qdrant(config.settings),
            collection=config.settings.qdrant_collection,
            embedder=self.embedder,
            rrf_k=config.retrieval.rrf_k,
            sparse_weight=config.retrieval.sparse_weight,
        )

    def warmup(self) -> None:
        """Load the embedding and reranking models now, not on the first user request."""
        embedded = self.embedder.embed(["warm-up"])
        if self.config.retrieval.rerank_enabled:
            dummy = RetrievedChunk(chunk_id="warmup", text="warm-up", score=0.0)
            self.reranker.rerank("warm-up", [dummy], 1)
        _ = embedded.dense.shape

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> RetrievalResult:
        """Run the configured pipeline. ``top_k``/``filters`` override config."""
        rc = self.config.retrieval
        final_k = top_k or rc.rerank_top_k if rc.rerank_enabled else (top_k or rc.top_k)
        active_filters = {**rc.filters, **(filters or {})} or None

        result = RetrievalResult(mode=rc.mode, reranked=rc.rerank_enabled)

        # Dense/sparse search (embed happens inside HybridRetriever).
        started = time.perf_counter()
        candidates = self._hybrid.retrieve(
            query=query,
            mode=rc.mode,
            fetch_k=max(rc.fetch_k, rc.top_k),
            top_k=rc.top_k,
            filters=active_filters,
        )
        result.search_ms = (time.perf_counter() - started) * 1000

        if rc.rerank_enabled and candidates:
            started = time.perf_counter()
            result.chunks = self.reranker.rerank(query, candidates, final_k)
            result.rerank_ms = (time.perf_counter() - started) * 1000
        else:
            result.chunks = candidates[:final_k]

        return result
