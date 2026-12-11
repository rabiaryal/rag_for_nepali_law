"""Shared pytest fixtures."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests hermetic: no real API keys, no Langfuse, dev environment."""
    monkeypatch.setenv("NPL_RAG_ENV", "test")
    monkeypatch.setenv("NPL_RAG_LANGFUSE_ENABLED", "false")
    monkeypatch.setenv("NPL_RAG_API_KEY", "change-me-local-api-key")
    monkeypatch.delenv("NPL_RAG_EXPERIMENT", raising=False)
