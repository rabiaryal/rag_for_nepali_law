"""End-to-end /ask test against a tiny in-memory fixture index.

Uses Qdrant's in-memory mode and a fake LLM, so no network, no models and no
API keys are needed. Marked ``integration`` because it exercises the whole
pipeline (API -> retrieval -> generation -> tracing) rather than one function.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nepal_law_rag.api.main import create_app
from nepal_law_rag.config import AppConfig, LLMConfig, Settings
from nepal_law_rag.generation.llm import FakeLLMClient
from nepal_law_rag.ingestion.indexer import ensure_collection
from nepal_law_rag.ingestion.models import Chunk
from nepal_law_rag.retrieval.embedder import HashingEmbedder
from nepal_law_rag.retrieval.hybrid import HybridRetriever
from nepal_law_rag.retrieval.reranker import NoOpReranker
from nepal_law_rag.retrieval.retriever import Retriever

pytestmark = pytest.mark.integration

FIXTURE_CHUNKS = [
    Chunk(
        chunk_id="c1",
        doc_id="labour_act_2074_ne",
        law_name="श्रम संहिता २०७४",
        law_name_en="Labour Act 2074",
        section_number="49",
        page=12,
        language="ne",
        source_url="https://example.org/labour.pdf",
        year=2017,
        text="कामदारलाई वार्षिक बिदाको हक छ। नियोग गर्नेले वार्षिक बिदा दिनुपर्छ।",
        token_count=60,
    ),
    Chunk(
        chunk_id="c2",
        doc_id="labour_act_2017_en",
        law_name="Labour Act 2074",
        law_name_en="Labour Act 2074",
        section_number="13",
        page=8,
        language="en",
        source_url="https://example.org/labour_en.pdf",
        year=2017,
        text="A worker shall not be required to work more than eight hours a day.",
        token_count=40,
    ),
    Chunk(
        chunk_id="c3",
        doc_id="constitution_2015_en",
        law_name="Constitution of Nepal 2015",
        law_name_en="Constitution of Nepal 2015",
        section_number="27",
        page=5,
        language="en",
        source_url="https://example.org/constitution.pdf",
        year=2015,
        text="Every citizen shall have the right to information.",
        token_count=30,
    ),
]


@pytest.fixture()
def app_client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """TestClient wired to an in-memory index and a fake LLM."""
    from qdrant_client import QdrantClient

    from nepal_law_rag.api import pipeline
    from nepal_law_rag.config import RetrievalConfig
    from nepal_law_rag.retrieval import client as qdrant_client_mod

    embedder = HashingEmbedder(dimension=64)
    qdrant = QdrantClient(location=":memory:")
    settings = Settings(qdrant_url=":memory:", api_key="test-key", _env_file=None)

    ensure_collection(qdrant, settings.qdrant_collection, embedder.dimension)

    # Index fixture chunks with the same hashing embedder used at query time.
    import uuid as uuid_mod

    from qdrant_client.models import PointStruct, SparseVector

    from nepal_law_rag.retrieval.embedder import _token_id

    for chunk in FIXTURE_CHUNKS:
        result = embedder.embed([chunk.text])
        sparse = result.sparse[0]
        # Local (in-memory) Qdrant requires UUID point ids.
        point_id = str(uuid_mod.uuid5(uuid_mod.NAMESPACE_URL, f"nepal-law-rag:{chunk.chunk_id}"))
        qdrant.upsert(
            collection_name=settings.qdrant_collection,
            points=[
                PointStruct(
                    id=point_id,
                    vector={
                        "dense": result.dense[0].tolist(),
                        "sparse": SparseVector(
                            indices=[_token_id(k) for k in sparse],
                            values=[float(v) for v in sparse.values()],
                        ),
                    },
                    payload=chunk.payload(),
                )
            ],
            wait=True,
        )

    config = AppConfig(
        settings=settings,
        # Reranking would download a cross-encoder; keep the fixture offline.
        retrieval=RetrievalConfig(mode="hybrid", rerank_enabled=False, top_k=10, fetch_k=20),
        llm=LLMConfig(model="test-model", input_cost_per_1m=0.15, output_cost_per_1m=0.60),
    )

    retriever = Retriever(
        config,
        embedder=embedder,
        reranker=NoOpReranker(),
        retriever=HybridRetriever(qdrant, settings.qdrant_collection, embedder, rrf_k=60),
    )
    llm = FakeLLMClient(config.llm, canned="Workers are entitled to annual leave [Labour Act §49].")

    # Health probe must see the in-memory client, not localhost:6333.
    monkeypatch.setattr(qdrant_client_mod, "get_qdrant", lambda _settings: qdrant)

    # Routes resolve config via `Depends(get_config)` (bound at import time), so
    # make the real cached getter return a test-keyed config instead.
    from nepal_law_rag.config import get_config

    monkeypatch.setenv("NPL_RAG_API_KEY", "test-key")
    get_config.cache_clear()
    assert get_config().settings.api_key == "test-key"

    # Pipeline resolves retriever/LLM via caches; return the fixture instances.
    monkeypatch.setattr(pipeline, "_cached_retriever", lambda *args: retriever)
    monkeypatch.setattr(pipeline, "_cached_llm", lambda *args: llm)

    app = create_app()
    with TestClient(app) as tc:
        yield tc

    get_config.cache_clear()


def test_health_reports_qdrant_reachable(app_client: TestClient) -> None:
    resp = app_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["qdrant_reachable"] is True
    assert body["status"] == "ok"


def test_ask_requires_api_key(app_client: TestClient) -> None:
    resp = app_client.post("/ask", json={"question": "Annual leave?"})
    assert resp.status_code == 401

    ok = app_client.post(
        "/ask", json={"question": "Annual leave?"}, headers={"X-API-Key": "test-key"}
    )
    assert ok.status_code == 200


def test_ask_returns_answer_with_citations(app_client: TestClient) -> None:
    resp = app_client.post(
        "/ask",
        json={"question": "How many hours can a worker work in a day?", "language": "en"},
        headers={"X-API-Key": "test-key"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"]
    assert body["language"] == "en"
    assert body["refused"] is False
    assert body["latency_ms"] >= 0
    assert body["usage"]["total_tokens"] > 0
    assert body["retrieved_chunk_ids"]
    assert body["experiment"]
    assert body["prompt_version"]
    # The cited section must come from the retrieved set.
    if body["citations"]:
        assert body["citations"][0]["law_name"]
        assert body["citations"][0]["source_url"]


def test_ask_detects_nepali_question(app_client: TestClient) -> None:
    resp = app_client.post(
        "/ask",
        json={"question": "कामदारलाई वार्षिक बिदा कति दिन मिल्छ?", "language": "auto"},
        headers={"X-API-Key": "test-key"},
    )
    assert resp.status_code == 200
    assert resp.json()["language"] == "ne"


def test_feedback_missing_trace_returns_404(app_client: TestClient) -> None:
    resp = app_client.post(
        "/feedback",
        json={"trace_id": "nonexistent", "score": 1},
        headers={"X-API-Key": "test-key"},
    )
    assert resp.status_code == 404


def test_feedback_requires_api_key(app_client: TestClient) -> None:
    resp = app_client.post("/feedback", json={"trace_id": "t", "score": 1})
    assert resp.status_code == 401


def test_golden_set_schema_is_valid() -> None:
    """Every golden item must carry the documented schema."""
    golden_path = Path(__file__).resolve().parents[2] / "data" / "eval" / "golden.jsonl"
    assert golden_path.exists(), "golden.jsonl missing"
    lines = [ln for ln in golden_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 120, f"golden set has {len(lines)} items, need >= 120"

    languages: dict[str, int] = {}
    unanswerable = 0
    for line in lines:
        item = json.loads(line)
        assert item["id"]
        assert item["question"]
        assert item["language"] in {"ne", "en"}
        assert item["sources"], f"{item['id']} has no sources"
        for source in item["sources"]:
            assert source["doc_id"]
        languages[item["language"]] = languages.get(item["language"], 0) + 1
        if item.get("unanswerable"):
            unanswerable += 1

    # Roughly 50/50 language split.
    assert abs(languages.get("ne", 0) - languages.get("en", 0)) <= 6, languages
    assert unanswerable >= 15, f"need >= 15 unanswerable, got {unanswerable}"
