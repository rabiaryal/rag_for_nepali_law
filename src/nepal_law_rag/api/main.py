"""FastAPI application entrypoint."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from nepal_law_rag import __version__
from nepal_law_rag.api.routes import router

logger = logging.getLogger(__name__)


def _warm_models() -> None:
    """Load the embedding and reranking models in the background at startup."""
    from nepal_law_rag.api.pipeline import _cached_retriever
    from nepal_law_rag.config import get_config

    try:
        config = get_config()
        _cached_retriever(
            config.experiment,
            config.settings.qdrant_collection,
            config.settings.embedder_name,
            config.settings.reranker_name,
        ).warmup()
        logger.info("Models warmed up")
    except Exception:
        logger.exception("Model warm-up failed; the first request will load them instead")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Without this the first question after every restart waits for the models to load.
    if os.environ.get("NPL_RAG_ENV") != "test" and os.environ.get("NPL_RAG_WARMUP", "1") != "0":
        threading.Thread(target=_warm_models, daemon=True).start()
    yield


def create_app() -> FastAPI:
    """Application factory (keeps tests free of import-time side effects)."""
    app = FastAPI(
        title="Nepal Law RAG",
        description=(
            "Bilingual (Nepali/English) retrieval-augmented question answering over "
            "Nepal's Constitution and public Acts, with citations to law, section and page."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()
