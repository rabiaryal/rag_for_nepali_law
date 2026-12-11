"""End-to-end test of the eval runner against a tiny fixture index.

Proves that run_one() produces a real EvalResult, writes .md + .json reports,
and that the comparison table renders — all offline (in-memory Qdrant + fake LLM).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nepal_law_rag.config import AppConfig, LLMConfig, RetrievalConfig, Settings
from nepal_law_rag.evals.report import render_comparison, write_report
from nepal_law_rag.generation.answerer import Answerer
from nepal_law_rag.generation.llm import FakeLLMClient
from nepal_law_rag.ingestion.indexer import ensure_collection
from nepal_law_rag.ingestion.models import Chunk
from nepal_law_rag.retrieval.embedder import HashingEmbedder, _token_id
from nepal_law_rag.retrieval.hybrid import HybridRetriever
from nepal_law_rag.retrieval.retriever import Retriever

pytestmark = pytest.mark.integration

GOLDEN = [
    {
        "id": "t1",
        "question": "How many hours can a worker work per day?",
        "language": "en",
        "sources": [{"doc_id": "labour_en", "page": 8}],
        "reference": "Eight hours.",
        "unanswerable": False,
    },
    {
        "id": "t2",
        "question": "कामको समय कति घण्टा?",
        "language": "ne",
        "sources": [{"doc_id": "labour_ne", "page": 5}],
        "reference": "आठ घण्टा।",
        "unanswerable": False,
    },
    {
        "id": "t3",
        "question": "What is the price of rice on the moon?",
        "language": "en",
        "sources": [{"doc_id": "labour_en", "page": 8}],
        "reference": "n/a",
        "unanswerable": True,
    },
]

CHUNKS = [
    Chunk(
        chunk_id="f1",
        doc_id="labour_en",
        law_name="Labour Act 2074",
        law_name_en="Labour Act 2074",
        section_number="13",
        page=8,
        language="en",
        source_url="https://example.org/labour_en.pdf",
        text="A worker shall not be required to work more than eight hours a day.",
        token_count=30,
    ),
    Chunk(
        chunk_id="f2",
        doc_id="labour_ne",
        law_name="श्रम संहिता २०७४",
        section_number="14",
        page=5,
        language="ne",
        source_url="https://example.org/labour_ne.pdf",
        text="दैनिक कामको समय आठ घण्टा भन्दा बढी हुन दिँदैन।",
        token_count=40,
    ),
]


@pytest.fixture()
def eval_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Build a fixture Retriever/Answerer pair plus the pieces run_one needs."""
    from qdrant_client import QdrantClient

    embedder = HashingEmbedder(dimension=64)
    qdrant = QdrantClient(location=":memory:")
    settings = Settings(qdrant_url=":memory:", api_key="test-key", _env_file=None)
    ensure_collection(qdrant, settings.qdrant_collection, embedder.dimension)

    from qdrant_client.models import PointStruct, SparseVector

    for chunk in CHUNKS:
        result = embedder.embed([chunk.text])
        sparse = result.sparse[0]
        import uuid as uuid_mod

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
        retrieval=RetrievalConfig(mode="hybrid", rerank_enabled=False, top_k=10, fetch_k=20),
        llm=LLMConfig(model="test-model"),
    )
    retriever = Retriever(
        config,
        embedder=embedder,
        retriever=HybridRetriever(qdrant, settings.qdrant_collection, embedder, rrf_k=60),
    )
    llm = FakeLLMClient(config.llm, canned="Eight hours per day [Labour Act §13].")
    # Behave like a real model: refuse when the question is out of the corpus.
    original_generate = llm.generate

    def _generate(system: str, user: str):
        if "moon" in user.lower():
            from nepal_law_rag.generation.llm import LLMResult

            return LLMResult(
                text="The provided context is insufficient.",
                prompt_tokens=50,
                completion_tokens=10,
                latency_ms=1.0,
                model=config.llm.model,
            )
        return original_generate(system, user)

    llm.generate = _generate  # type: ignore[method-assign]
    answerer = Answerer(config, llm)
    return config, retriever, answerer, llm


def test_run_eval_produces_report_and_metrics(eval_env, tmp_path: Path, monkeypatch) -> None:
    """run_one-like flow: retrieval metrics + refusal accuracy + report files."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

    _config, retriever, answerer, _llm = eval_env

    # Patch run_eval's constructors so it uses the fixture components.
    import run_eval as run_eval_mod

    monkeypatch.setattr(run_eval_mod, "load_golden", lambda *a, **k: GOLDEN)
    monkeypatch.setattr(run_eval_mod, "Retriever", lambda cfg: retriever)
    monkeypatch.setattr(
        run_eval_mod, "create_llm_client", lambda cfg, api_key="", fake=False: answerer.llm
    )
    monkeypatch.setattr(run_eval_mod, "Answerer", lambda cfg, llm: answerer)
    # Golden path not needed since load_golden is patched.
    monkeypatch.setattr(run_eval_mod, "GOLDEN_PATH", tmp_path / "missing.jsonl")

    # Never let a developer's real key in .env turn this offline test into a paid Ragas run.
    monkeypatch.setenv("NPL_RAG_LLM_API_KEY", "")

    result = run_eval_mod.run_one(None)

    assert result.sample_count == 3
    assert 0.0 <= result.retrieval.recall_at_5 <= 1.0
    # the unanswerable question is excluded from retrieval scoring
    assert result.retrieval.count == 2
    # Refusal accuracy computed offline (no LLM key).
    assert result.answers.refusal_accuracy == 1.0
    # Ragas skipped without a key -> None, and therefore not gated.
    assert result.answers.faithfulness is None
    assert result.performance["p50_latency_ms"] > 0
    assert result.performance["cost_per_1k_queries_usd"] > 0

    md_path, json_path = write_report(result, tmp_path)
    assert md_path.exists() and json_path.exists()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["config_name"] == result.config_name
    assert payload["gate"]["passed"] is True


def test_compare_table_renders_for_all_configs(tmp_path: Path) -> None:
    from nepal_law_rag.evals.answer_metrics import AnswerMetrics
    from nepal_law_rag.evals.report import EvalResult
    from nepal_law_rag.evals.retrieval_metrics import RetrievalMetrics

    results = [
        EvalResult(
            config_name=name,
            retrieval=RetrievalMetrics(recall_at_5=0.6, mrr=0.5, ndcg_at_10=0.55, count=3),
            answers=AnswerMetrics(refusal_accuracy=1.0, count=2, refusal_count=1),
            performance={
                "p50_latency_ms": 900.0,
                "p95_latency_ms": 2000.0,
                "cost_per_1k_queries_usd": 0.5,
            },
            sample_count=3,
        )
        for name in ("dense_only", "hybrid", "hybrid_rerank")
    ]
    table = render_comparison(results)
    assert table.count("| dense_only |") == 1
    assert table.count("| hybrid |") == 1
    assert table.count("| hybrid_rerank |") == 1
    assert "recall@5" in table.splitlines()[2]
