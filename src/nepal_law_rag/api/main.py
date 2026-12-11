"""FastAPI application entrypoint."""

from __future__ import annotations

from fastapi import FastAPI

from nepal_law_rag import __version__
from nepal_law_rag.api.routes import router


def create_app() -> FastAPI:
    """Application factory (keeps tests free of import-time side effects)."""
    app = FastAPI(
        title="Nepal Law RAG",
        description=(
            "Bilingual (Nepali/English) retrieval-augmented question answering over "
            "Nepal's Constitution and public Acts, with citations to law, section and page."
        ),
        version=__version__,
    )
    app.include_router(router)
    return app


app = create_app()
