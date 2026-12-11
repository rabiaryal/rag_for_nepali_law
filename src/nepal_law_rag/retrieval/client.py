"""Qdrant client helpers shared by ingestion and retrieval."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from qdrant_client import QdrantClient

from nepal_law_rag.config import Settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=8)
def _cached_client(url: str, api_key: str, timeout: int) -> QdrantClient:
    kwargs: dict[str, Any] = {"url": url, "timeout": timeout}
    if api_key:
        kwargs["api_key"] = api_key
    client = QdrantClient(**kwargs)
    logger.debug("Created Qdrant client for %s", url)
    return client


def get_qdrant(settings: Settings) -> QdrantClient:
    """Return a cached Qdrant client for the given settings.

    Keyed on connection parameters rather than the Settings object, because
    pydantic models are unhashable by default.
    """
    return _cached_client(settings.qdrant_url, settings.qdrant_api_key, 30)


async def qdrant_ready(settings: Settings) -> bool:
    """Cheap reachability check used by ``GET /health``."""
    try:
        return get_qdrant(settings).get_collections() is not None
    except Exception as exc:
        logger.warning("Qdrant not reachable: %s", exc)
        return False


def clear_qdrant_cache() -> None:
    """Drop cached clients (tests use this to swap URLs)."""
    _cached_client.cache_clear()
