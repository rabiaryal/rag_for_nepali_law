"""Executes a routing decision as a bounded sequence of retrieval tool calls.

Tools:
    lookup_section(doc_id, section)  exact fetch by section number (metadata filter)
    search_law(query, doc_ids)       hybrid search + rerank, optionally restricted to laws
    refuse(reason)                   no retrieval; the caller returns a refusal

Every call is recorded as a ``ToolCall`` so the full trace (route, tools, arguments,
result counts, timings) can be returned to the client and logged to Langfuse.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from nepal_law_rag.retrieval.hybrid import RetrievedChunk
from nepal_law_rag.retrieval.retriever import Retriever
from nepal_law_rag.routing.router import QueryRouter, Route, RouteDecision


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    n_results: int = 0
    ms: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "args": self.args,
            "n_results": self.n_results,
            "ms": round(self.ms, 2),
        }


@dataclass
class AgentOutcome:
    decision: RouteDecision
    chunks: list[RetrievedChunk] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    refused: bool = False
    search_ms: float = 0.0
    rerank_ms: float = 0.0


class RoutedRetriever:
    def __init__(
        self,
        retriever: Retriever,
        router: QueryRouter,
        max_tool_calls: int = 4,
        max_context_chunks: int = 8,
    ) -> None:
        self.retriever = retriever
        self.router = router
        self.max_tool_calls = max_tool_calls
        self.max_context_chunks = max_context_chunks

    # -- tools -----------------------------------------------------------------
    def _search_law(
        self, out: AgentOutcome, query: str, doc_ids: list[str], top_k: int | None
    ) -> list[RetrievedChunk]:
        started = time.perf_counter()
        filters = {"doc_id": doc_ids} if doc_ids else None
        result = self.retriever.retrieve(query=query, top_k=top_k, filters=filters)
        out.search_ms += result.search_ms
        out.rerank_ms += result.rerank_ms
        out.tool_calls.append(
            ToolCall(
                "search_law",
                {"query": query, "doc_ids": doc_ids},
                len(result.chunks),
                (time.perf_counter() - started) * 1000,
            )
        )
        return result.chunks

    def _lookup_section(
        self, out: AgentOutcome, doc_id: str | None, section: str, query: str
    ) -> list[RetrievedChunk]:
        started = time.perf_counter()
        filters: dict[str, Any] = {"section_number": section}
        if doc_id:
            filters["doc_id"] = doc_id
        result = self.retriever.retrieve(query=query, top_k=3, filters=filters)
        out.search_ms += result.search_ms
        out.rerank_ms += result.rerank_ms
        out.tool_calls.append(
            ToolCall(
                "lookup_section",
                {"doc_id": doc_id, "section": section},
                len(result.chunks),
                (time.perf_counter() - started) * 1000,
            )
        )
        return result.chunks

    # -- orchestration -----------------------------------------------------------
    def run(self, question: str, language: str, top_k: int | None = None) -> AgentOutcome:
        decision = self.router.route(question, language)
        out = AgentOutcome(decision=decision)

        if decision.route in (Route.CHITCHAT, Route.OUT_OF_SCOPE):
            out.refused = True
            out.tool_calls.append(ToolCall("refuse", {"reason": decision.route.value}))
            return out

        gathered: list[list[RetrievedChunk]] = []

        # 1) exact section lookups first: they are the most precise evidence.
        for ref in decision.section_refs:
            if len(out.tool_calls) >= self.max_tool_calls - 1:
                break
            gathered.append(self._lookup_section(out, ref.doc_id, ref.section, question))

        # 2) semantic search(es).
        queries = decision.sub_queries if decision.route is Route.MULTI_DOC else [question]
        for query in queries:
            if len(out.tool_calls) >= self.max_tool_calls:
                break
            gathered.append(self._search_law(out, query, decision.doc_ids, top_k))

        out.chunks = _merge(gathered, self.max_context_chunks)
        return out


def _merge(result_lists: list[list[RetrievedChunk]], limit: int) -> list[RetrievedChunk]:
    """Round-robin merge with de-duplication so every sub-query keeps a seat."""
    merged: list[RetrievedChunk] = []
    seen: set[str] = set()
    depth = max((len(r) for r in result_lists), default=0)
    for i in range(depth):
        for results in result_lists:
            if i < len(results) and results[i].chunk_id not in seen:
                seen.add(results[i].chunk_id)
                merged.append(results[i])
                if len(merged) >= limit:
                    return merged
    return merged
