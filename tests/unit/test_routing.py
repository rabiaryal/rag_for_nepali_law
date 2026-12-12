from __future__ import annotations

import json

from nepal_law_rag.config import LLMConfig
from nepal_law_rag.generation.llm import FakeLLMClient
from nepal_law_rag.retrieval.hybrid import RetrievedChunk
from nepal_law_rag.routing.agent import _merge
from nepal_law_rag.routing.router import QueryRouter, Route, detect_docs, extract_section_refs


def _llm(payload: dict | str) -> FakeLLMClient:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return FakeLLMClient(LLMConfig(), canned=text)


def test_detect_docs_english_and_nepali() -> None:
    assert detect_docs("What does the Labour Act say about leave?") == ["labour_act_2074_ne"]
    assert detect_docs("संविधानमा मौलिक हक") == ["constitution_2015_ne"]
    assert detect_docs("weather in Pokhara") == []


def test_extract_section_refs_normalizes_devanagari_digits() -> None:
    refs = extract_section_refs("धारा १७ के हो?", ["constitution_2015_ne"])
    assert [(r.section, r.doc_id) for r in refs] == [("17", "constitution_2015_ne")]


def test_article_with_number_implies_constitution() -> None:
    router = QueryRouter(llm=None)
    decision = router.route("What does Article 17 guarantee?")
    assert decision.route is Route.LAW_LOOKUP
    assert decision.doc_ids == ["constitution_2015_ne"]
    assert decision.section_refs[0].section == "17"
    assert decision.method == "rules"


def test_chitchat_never_calls_llm() -> None:
    llm = _llm({"route": "law_lookup"})
    decision = QueryRouter(llm).route("hello!")
    assert decision.route is Route.CHITCHAT
    assert llm.calls == []


def test_llm_out_of_scope() -> None:
    router = QueryRouter(_llm({"route": "out_of_scope", "sub_queries": [], "reason": "weather"}))
    assert router.route("What is the weather in Kathmandu?").route is Route.OUT_OF_SCOPE


def test_multi_doc_keeps_and_caps_sub_queries() -> None:
    payload = {"route": "multi_doc", "sub_queries": ["a", "b", "c", "d"], "reason": "x"}
    decision = QueryRouter(_llm(payload), max_sub_queries=3).route("compare things")
    assert decision.route is Route.MULTI_DOC
    assert decision.sub_queries == ["a", "b", "c"]


def test_multi_doc_without_sub_queries_degrades() -> None:
    decision = QueryRouter(_llm({"route": "multi_doc", "sub_queries": []})).route("q?")
    assert decision.route is Route.LAW_LOOKUP


def test_garbage_llm_output_falls_back() -> None:
    decision = QueryRouter(_llm("not json at all")).route("Some legal question")
    assert decision.route is Route.LAW_LOOKUP
    assert decision.method == "fallback"


def test_doc_filter_survives_llm_route() -> None:
    decision = QueryRouter(_llm({"route": "law_lookup"})).route("Labour Act overtime pay?")
    assert decision.doc_ids == ["labour_act_2074_ne"]


def _chunk(cid: str) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=cid, text=cid, score=1.0)


def test_merge_round_robin_dedupes_and_limits() -> None:
    merged = _merge([[_chunk("a"), _chunk("b")], [_chunk("a"), _chunk("c")], [_chunk("d")]], 4)
    assert [c.chunk_id for c in merged] == ["a", "d", "b", "c"]


def test_router_llm_call_overlaps_with_search_and_result_is_reused() -> None:
    import time

    from nepal_law_rag.generation.llm import LLMResult
    from nepal_law_rag.retrieval.retriever import RetrievalResult
    from nepal_law_rag.routing.agent import RoutedRetriever

    class SlowLLM(FakeLLMClient):
        def generate(self, system: str, user: str) -> LLMResult:
            time.sleep(0.3)
            return super().generate(system, user)

    class StubRetriever:
        calls = 0

        def retrieve(self, query: str, top_k=None, filters=None) -> RetrievalResult:
            StubRetriever.calls += 1
            time.sleep(0.3)
            return RetrievalResult(chunks=[_chunk("a")])

    llm = SlowLLM(LLMConfig(), canned=json.dumps({"route": "law_lookup", "sub_queries": []}))
    routed = RoutedRetriever(StubRetriever(), QueryRouter(llm))  # type: ignore[arg-type]

    started = time.perf_counter()
    outcome = routed.run("What is the notice period for dismissal?", "en")
    elapsed = time.perf_counter() - started

    assert elapsed < 0.55  # 0.3 s router + 0.3 s search would be 0.6 s one after the other
    assert StubRetriever.calls == 1  # the overlapped search was reused, not repeated
    assert [c.chunk_id for c in outcome.chunks] == ["a"]
    assert outcome.tool_calls[0].args["overlapped"] is True
