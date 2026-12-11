"""Unit tests for Qdrant indexer helpers (no network)."""

from __future__ import annotations

from typing import Any

import pytest

from nepal_law_rag.ingestion import indexer


class _FlakyClient:
    """Qdrant client double that fails `fail_times` upserts before succeeding."""

    def __init__(self, fail_times: int) -> None:
        self.fail_times = fail_times
        self.calls = 0

    def upsert(self, **kwargs: Any) -> None:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError("timed out")


def test_upsert_retries_after_transient_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(indexer.time, "sleep", lambda _s: None)
    client = _FlakyClient(fail_times=2)
    indexer._upsert_with_retry(client, "col", points=[], attempts=3)  # type: ignore[arg-type]
    assert client.calls == 3


def test_upsert_raises_after_exhausting_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(indexer.time, "sleep", lambda _s: None)
    client = _FlakyClient(fail_times=99)
    with pytest.raises(RuntimeError, match="timed out"):
        indexer._upsert_with_retry(client, "col", points=[], attempts=3)  # type: ignore[arg-type]
    assert client.calls == 3


def test_delete_doc_noop_when_collection_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    class _MissingClient:
        def collection_exists(self, name: str) -> bool:
            return False

        def delete(self, **kwargs: Any) -> None:  # pragma: no cover - must not run
            raise AssertionError("delete called on missing collection")

    settings = indexer.Settings(qdrant_collection="nope")  # type: ignore[call-arg]
    monkeypatch.setattr(indexer, "get_qdrant", lambda _s: _MissingClient())
    indexer.delete_doc("any", settings)


def test_count_doc_zero_when_collection_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    class _MissingClient:
        def collection_exists(self, name: str) -> bool:
            return False

    settings = indexer.Settings(qdrant_collection="nope")  # type: ignore[call-arg]
    monkeypatch.setattr(indexer, "get_qdrant", lambda _s: _MissingClient())
    assert indexer.count_doc("any", settings) == 0


def test_count_doc_returns_point_count(monkeypatch: pytest.MonkeyPatch) -> None:
    class _CountingClient:
        def collection_exists(self, name: str) -> bool:
            return True

        def count(self, **kwargs: Any) -> Any:
            assert kwargs["exact"] is True
            return type("R", (), {"count": 42})()

    settings = indexer.Settings(qdrant_collection="col")  # type: ignore[call-arg]
    monkeypatch.setattr(indexer, "get_qdrant", lambda _s: _CountingClient())
    assert indexer.count_doc("any", settings) == 42
