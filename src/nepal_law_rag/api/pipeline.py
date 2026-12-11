"""Request pipeline: language detection -> retrieval -> generation -> tracing."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from functools import lru_cache

from fastapi import HTTPException

from nepal_law_rag.api.cache import ResponseCache, cache_key
from nepal_law_rag.api.schemas import AskRequest, AskResponse, Citation, TokenUsage
from nepal_law_rag.config import AppConfig
from nepal_law_rag.generation.answerer import Answerer, AnswerResult, _refusal_text
from nepal_law_rag.generation.llm import LLMClient, create_llm_client
from nepal_law_rag.ingestion.loaders import detect_language
from nepal_law_rag.observability import tracing
from nepal_law_rag.observability.metrics import get_registry
from nepal_law_rag.retrieval.retriever import Retriever
from nepal_law_rag.routing import QueryRouter, RoutedRetriever

logger = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def _cached_retriever(experiment: str, collection: str, embedder: str, reranker: str) -> Retriever:
    """Reuse one Retriever (and its loaded models) per configuration."""
    from nepal_law_rag.config import load_config

    config = load_config(experiment if experiment != "base" else None)
    return Retriever(config)


@lru_cache(maxsize=4)
def _cached_llm(experiment: str, model: str, base_url: str, api_key: str) -> LLMClient:
    from nepal_law_rag.config import load_config

    config = load_config(experiment if experiment != "base" else None)
    return create_llm_client(config.llm, api_key=api_key)


_response_cache: ResponseCache | None = None


def get_response_cache(config: AppConfig) -> ResponseCache:
    global _response_cache
    if _response_cache is None:
        _response_cache = ResponseCache(
            maxsize=config.serving.cache_max_entries, ttl_s=config.serving.cache_ttl_s
        )
    return _response_cache


def reset_pipeline_cache() -> None:
    """Clear cached components (tests)."""
    global _response_cache
    _cached_retriever.cache_clear()
    _cached_llm.cache_clear()
    _response_cache = None


async def run_ask(
    request: AskRequest,
    config: AppConfig,
    on_token: Callable[[str], None] | None = None,
) -> AskResponse:
    """Full /ask pipeline: cache -> budget -> (route) -> retrieve -> generate -> metrics."""
    started = time.perf_counter()
    metrics = get_registry()

    question = request.question.strip()
    language: str = request.language
    if language == "auto":
        language = detect_language(question)

    # --- production controls: cache and spend guard -------------------------------
    cache = get_response_cache(config) if config.serving.cache_enabled else None
    key = cache_key(
        question,
        language,
        config.experiment,
        config.prompt_version,
        (request.top_k, sorted((request.filters or {}).items())),
    )
    hit: AskResponse | None = cache.get(key) if cache is not None else None
    if hit is not None:
        latency_ms = (time.perf_counter() - started) * 1000
        metrics.record(latency_ms, refused=hit.refused, cached=True, route=hit.route)
        return hit.model_copy(
            update={
                "cached": True,
                "latency_ms": round(latency_ms, 2),
                "usage": TokenUsage(),
                "trace_id": None,
            }
        )

    budget = config.serving.daily_budget_usd
    if budget > 0 and metrics.spent_today() >= budget:
        metrics.record_budget_rejection()
        raise HTTPException(
            status_code=429, detail="Daily LLM budget exhausted; try again tomorrow."
        )

    trace = tracing.start_trace(
        config.settings,
        name="ask",
        input={"question": question, "language": language},
        metadata={
            "experiment": config.experiment,
            "prompt_version": config.prompt_version,
            "retrieval_mode": config.retrieval.mode,
            "routing": config.routing.enabled,
        },
    )

    try:
        retriever = _cached_retriever(
            config.experiment,
            config.settings.qdrant_collection,
            config.settings.embedder_name,
            config.settings.reranker_name,
        )
        llm = _cached_llm(
            config.experiment,
            config.llm.model,
            config.llm.base_url,
            config.settings.llm_api_key,
        )
        answerer = Answerer(config, llm)

        route_name: str | None = None
        tool_calls: list[dict[str, object]] = []
        router_prompt = router_completion = 0
        refused_by_router = False

        if config.routing.enabled:
            routed = RoutedRetriever(
                retriever,
                QueryRouter(llm, max_sub_queries=config.routing.max_sub_queries),
                max_tool_calls=config.routing.max_tool_calls,
                max_context_chunks=config.routing.max_context_chunks,
            )
            with trace.span("route_and_retrieve", mode=config.retrieval.mode) as span:
                outcome = routed.run(question, language, request.top_k)
                chunks = outcome.chunks
                route_name = outcome.decision.route.value
                tool_calls = [t.as_dict() for t in outcome.tool_calls]
                refused_by_router = outcome.refused
                if outcome.decision.usage is not None:
                    router_prompt = outcome.decision.usage.prompt_tokens
                    router_completion = outcome.decision.usage.completion_tokens
                span.update(
                    output={
                        "decision": outcome.decision.as_dict(),
                        "tool_calls": tool_calls,
                        "chunk_ids": [c.chunk_id for c in chunks],
                        "search_ms": round(outcome.search_ms, 2),
                        "rerank_ms": round(outcome.rerank_ms, 2),
                    }
                )
        else:
            with trace.span(
                "retrieve", mode=config.retrieval.mode, rerank=config.retrieval.rerank_enabled
            ) as span:
                retrieval = retriever.retrieve(
                    query=question, top_k=request.top_k, filters=request.filters
                )
                chunks = retrieval.chunks
                span.update(
                    output={
                        "chunk_ids": retrieval.chunk_ids,
                        "scores": [c.score for c in chunks],
                        "search_ms": round(retrieval.search_ms, 2),
                        "rerank_ms": round(retrieval.rerank_ms, 2),
                    }
                )

        if refused_by_router:
            result = AnswerResult(answer=_refusal_text(language), refused=True)
        else:
            with trace.span("generate", model=config.llm.model) as span:
                result = answerer.answer(
                    question=question, language=language, retrieved=chunks, on_token=on_token
                )
                usage = result.usage
                span.update(
                    output={"answer": result.answer, "refused": result.refused},
                    usage={
                        "input": usage.prompt_tokens if usage else 0,
                        "output": usage.completion_tokens if usage else 0,
                    },
                    metadata={"dropped_citations": result.dropped_citations},
                )

        usage = result.usage
        prompt_tokens = (usage.prompt_tokens if usage else 0) + router_prompt
        completion_tokens = (usage.completion_tokens if usage else 0) + router_completion
        cost_usd = round(llm.cost_usd(prompt_tokens, completion_tokens), 6)
        latency_ms = (time.perf_counter() - started) * 1000

        trace.update(
            output={"answer": result.answer},
            metadata={
                "latency_ms": round(latency_ms, 2),
                "tokens": prompt_tokens + completion_tokens,
                "cost_usd": cost_usd,
                "route": route_name,
                "tool_calls": tool_calls,
                "retrieved_chunk_ids": [c.chunk_id for c in chunks],
                "language": language,
            },
        )
        trace.score("refused", 1.0 if result.refused else 0.0)
        trace.score("cost_usd", cost_usd)

        response = AskResponse(
            answer=result.answer,
            citations=[
                Citation(
                    doc_id=c.chunk_id,
                    law_name=c.law_name,
                    law_name_en=c.law_name_en,
                    section_number=c.section_number,
                    part=c.part,
                    chapter=c.chapter,
                    page=c.page,
                    language=c.language,
                    source_url=c.source_url,
                    snippet=c.snippet,
                    score=c.score,
                )
                for c in result.citations
            ],
            language=language,
            refused=result.refused,
            latency_ms=round(latency_ms, 2),
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                cost_usd=cost_usd,
            ),
            trace_id=trace.trace_id,
            experiment=config.experiment,
            prompt_version=config.prompt_version,
            retrieved_chunk_ids=[c.chunk_id for c in chunks],
            route=route_name,
            tool_calls=tool_calls,
        )
        metrics.record(
            latency_ms,
            cost_usd=cost_usd,
            tokens=prompt_tokens + completion_tokens,
            refused=result.refused,
            route=route_name,
        )
        if cache is not None:
            cache.put(key, response)
        return response
    except Exception:
        metrics.record_error()
        raise
    finally:
        trace.flush()
