"""Cross-encoder reranking with a multilingual model (bge-reranker-v2-m3)."""

from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from typing import Any

from nepal_law_rag.retrieval.hybrid import RetrievedChunk

logger = logging.getLogger(__name__)


class Reranker(ABC):
    """Swappable reranker backend."""

    @abstractmethod
    def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        """Score query/chunk pairs and return the best ``top_k``."""


class NoOpReranker(Reranker):
    """Pass-through reranker used when reranking is disabled in config."""

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        return chunks[:top_k]


class CrossEncoderReranker(Reranker):
    """``BAAI/bge-reranker-v2-m3`` cross-encoder, lazy-loaded."""

    _lock = threading.Lock()

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        batch_size: int = 16,
        max_length: int = 512,
    ) -> None:
        self._model_name = model_name
        self._max_length = max_length
        self._batch_size = batch_size
        self._model: Any = None

    def _load(self) -> Any:
        with self._lock:
            if self._model is None:
                from sentence_transformers import CrossEncoder

                logger.info("Loading reranker %s", self._model_name)
                self._model = CrossEncoder(self._model_name, max_length=self._max_length)
        return self._model

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        if not chunks:
            return []
        model = self._load()
        pairs = [(query, c.text) for c in chunks]
        scores = model.predict(pairs, batch_size=self._batch_size)
        scored = sorted(
            zip(chunks, scores, strict=False), key=lambda cs: float(cs[1]), reverse=True
        )
        reranked: list[RetrievedChunk] = []
        for chunk, score in scored[:top_k]:
            chunk.score = float(score)
            reranked.append(chunk)
        return reranked


def create_reranker(enabled: bool, model_name: str, max_length: int = 512) -> Reranker:
    """Reranker factory."""
    if not enabled:
        return NoOpReranker()
    return CrossEncoderReranker(model_name=model_name, max_length=max_length)
