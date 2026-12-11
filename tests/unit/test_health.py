"""Smoke tests for the API surface (Phase 1)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from nepal_law_rag.api.main import create_app
from nepal_law_rag.config import Settings


def test_health_endpoint_returns_ok(monkeypatch) -> None:
    """GET /health responds 200 and reports Qdrant reachability."""
    from nepal_law_rag.retrieval import client as qdrant_client

    monkeypatch.setattr(qdrant_client, "qdrant_ready", lambda _settings: _ready())
    # routes import qdrant_ready lazily from the module; patch the module attribute.
    import nepal_law_rag.api.routes as routes

    monkeypatch.setattr(
        "nepal_law_rag.retrieval.client.qdrant_ready",
        lambda _settings: _ready(),
    )
    assert routes is not None

    app = create_app()
    with TestClient(app) as tc:
        resp = tc.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] in {"ok", "degraded"}
    assert body["qdrant_reachable"] is False
    assert "version" in body


def _ready() -> bool:
    return False


def test_settings_default_prefix() -> None:
    """Settings read from the NPL_RAG_ prefixed environment."""
    s = Settings(_env_file=None)
    assert s.qdrant_collection == "nepal_law"
    assert s.env in {"dev", "test", "prod"}


def test_config_loads_base_yaml() -> None:
    from nepal_law_rag.config import load_config

    cfg = load_config()
    assert cfg.chunking.target_tokens > 0
    assert cfg.retrieval.mode in {"dense", "sparse", "hybrid"}
    assert cfg.thresholds.min_recall_at_5 > 0


def test_experiment_overlay_merges() -> None:
    from nepal_law_rag.config import load_config

    dense = load_config("dense_only")
    hybrid_rerank = load_config("hybrid_rerank")
    assert dense.retrieval.mode == "dense"
    assert dense.retrieval.rerank_enabled is False
    assert hybrid_rerank.retrieval.mode == "hybrid"
    assert hybrid_rerank.retrieval.rerank_enabled is True
    assert hybrid_rerank.retrieval.top_k == 30
    # Overlay does not drop base keys.
    assert hybrid_rerank.thresholds.min_faithfulness > 0
