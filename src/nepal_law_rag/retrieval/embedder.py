"""Embedder interface with a BGE-M3 implementation (dense + sparse in one model)."""

from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Qdrant sparse vector index has practical limits; cap vocabulary per vector.
MAX_SPARSE_TOKENS = 256


def _token_id(token: str) -> int:
    """Deterministic 32-bit hash (Python's ``hash`` is salted per process)."""
    import zlib

    return zlib.crc32(token.encode("utf-8")) & 0x7FFFFFFF


@dataclass
class EmbeddingResult:
    """Dense vectors plus sparse (BM25-style) vectors for the same inputs."""

    dense: np.ndarray  # (n, dim) float32
    # token -> weight; the indexer hashes tokens to integer ids for Qdrant.
    sparse: list[dict[str, float]] = field(default_factory=list)


class Embedder(ABC):
    """Swappable embedding backend."""

    @abstractmethod
    def embed(self, texts: list[str]) -> EmbeddingResult:
        """Embed a batch of texts into dense and sparse vectors."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dense vector dimensionality."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Model identifier recorded in metadata/traces."""


class BgeM3Embedder(Embedder):
    """``BAAI/bge-m3`` via FlagEmbedding: dense + sparse (colbert ignored) in one pass.

    Lazy-loads the model on first use so importing the module stays cheap for tests.
    """

    _lock = threading.Lock()

    def __init__(self, model_name: str = "BAAI/bge-m3", batch_size: int = 16) -> None:
        self._model_name = model_name
        self._batch_size = batch_size
        self._model: Any = None
        self._dimension: int | None = None

    def _load(self) -> Any:
        with self._lock:
            if self._model is None:
                from FlagEmbedding import BGEM3FlagModel

                logger.info("Loading embedding model %s", self._model_name)
                self._model = BGEM3FlagModel(self._model_name, use_fp16=True)
                self._dimension = int(self._model.model.config.hidden_size)
        return self._model

    @property
    def dimension(self) -> int:
        self._load()
        assert self._dimension is not None
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed(self, texts: list[str]) -> EmbeddingResult:
        if not texts:
            return EmbeddingResult(dense=np.zeros((0, 1), dtype=np.float32))
        model = self._load()
        output = model.encode(
            texts,
            batch_size=self._batch_size,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        dense = np.asarray(output["dense_vecs"], dtype=np.float32)
        sparse_dicts = [_to_token_weights(vec) for vec in output["lexical_weights"]]
        return EmbeddingResult(dense=dense, sparse=sparse_dicts)


class HashingEmbedder(Embedder):
    """Deterministic, dependency-free embedder for tests and offline fixtures.

    Hashes character n-grams into a fixed-size vector. Not useful for real
    retrieval quality, but stable across runs and fast — ideal for unit tests.
    """

    def __init__(self, dimension: int = 64) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return f"hashing-{self._dimension}"

    def embed(self, texts: list[str]) -> EmbeddingResult:
        vectors = np.zeros((len(texts), self._dimension), dtype=np.float32)
        sparse: list[dict[str, float]] = []
        for row, text in enumerate(texts):
            counts: dict[str, float] = {}
            for token in text.lower().split():
                counts[token] = counts.get(token, 0.0) + 1.0
                idx = _token_id(token) % self._dimension
                vectors[row, idx] += 1.0
            norm = float(np.linalg.norm(vectors[row]))
            if norm > 0:
                vectors[row] /= norm
            # Sparse vectors keep token -> weight; the indexer hashes to int ids.
            sparse.append(counts)
        return EmbeddingResult(dense=vectors, sparse=sparse)


def _to_token_weights(raw: Any) -> dict[str, float]:
    """Normalize FlagEmbedding lexical weights to ``{token: float}``."""
    if isinstance(raw, dict):
        return {str(k): float(v) for k, v in raw.items()}
    # Some versions return parallel id/value arrays.
    try:
        ids, weights = raw
        return {str(i): float(w) for i, w in zip(ids, weights, strict=False)}
    except Exception:
        logger.warning("Unexpected lexical weight type: %s", type(raw))
        return {}


@lru_cache(maxsize=4)
def create_embedder(model_name: str, backend: str = "bge-m3") -> Embedder:
    """Embedder factory — the only place that knows concrete classes.

    Cached: BGE-M3 takes minutes to load; callers (ingest loop, retriever)
    share one instance per model name.
    """
    if backend in {"hashing", "test"}:
        return HashingEmbedder()
    return BgeM3Embedder(model_name=model_name)
