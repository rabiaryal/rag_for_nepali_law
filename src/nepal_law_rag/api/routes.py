"""API routes."""

from __future__ import annotations

import asyncio
import json
import logging
import queue
import threading
import time
from collections.abc import Iterator
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Response, status
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from nepal_law_rag import __version__
from nepal_law_rag.api.schemas import (
    AskRequest,
    AskResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
)
from nepal_law_rag.config import AppConfig, get_config

logger = logging.getLogger(__name__)
router = APIRouter()


async def _check_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    config: AppConfig = Depends(get_config),
) -> None:
    """Reject requests without a valid key (skipped when no key is configured)."""
    expected = config.settings.api_key
    if not expected or expected == "change-me-local-api-key":
        if config.settings.env == "prod":
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Server API key is not configured.",
            )
        return
    if x_api_key != expected:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key.")


@router.get("/health", response_model=HealthResponse)
async def health(config: AppConfig = Depends(get_config)) -> HealthResponse:
    """Liveness probe: reports whether Qdrant is reachable."""
    reachable = False
    try:
        from nepal_law_rag.retrieval.client import qdrant_ready

        reachable = await qdrant_ready(config.settings)
    except Exception:
        logger.exception("Qdrant health check failed")
    return HealthResponse(
        status="ok" if reachable else "degraded",
        version=__version__,
        qdrant_reachable=reachable,
        experiment=config.experiment,
    )


@router.post("/ask", response_model=AskResponse, dependencies=[Depends(_check_api_key)])
async def ask(request: AskRequest, config: AppConfig = Depends(get_config)) -> AskResponse:
    """Answer a question with citations to law, section and page."""
    from nepal_law_rag.api.pipeline import run_ask

    started = time.perf_counter()
    try:
        return await run_ask(request, config)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("ask failed")
        raise HTTPException(status_code=500, detail=f"Internal error: {exc}") from exc
    finally:
        logger.info("ask total %.1f ms", (time.perf_counter() - started) * 1000)


@router.post("/ask/stream", dependencies=[Depends(_check_api_key)])
async def ask_stream(
    request: AskRequest, config: AppConfig = Depends(get_config)
) -> StreamingResponse:
    """Same as /ask, streamed as newline-delimited JSON.

    Events: ``{"type": "token", "text": ...}`` while the model writes, then one
    ``{"type": "done", "response": AskResponse}`` carrying the citation-validated
    answer, or ``{"type": "error", "detail": ...}``.
    """
    from nepal_law_rag.api.pipeline import run_ask

    events: queue.Queue[dict[str, Any] | None] = queue.Queue()

    def worker() -> None:
        # The pipeline is blocking (models, HTTP), so it runs off the event loop.
        try:
            response = asyncio.run(
                run_ask(
                    request, config, on_token=lambda t: events.put({"type": "token", "text": t})
                )
            )
            events.put({"type": "done", "response": response.model_dump(mode="json")})
        except HTTPException as exc:
            events.put({"type": "error", "detail": str(exc.detail)})
        except Exception as exc:
            logger.exception("ask stream failed")
            events.put({"type": "error", "detail": f"Internal error: {exc}"})
        finally:
            events.put(None)

    def lines() -> Iterator[str]:
        threading.Thread(target=worker, daemon=True).start()
        while (event := events.get()) is not None:
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingResponse(
        lines(),
        media_type="application/x-ndjson",
        # Tell nginx not to buffer, otherwise tokens arrive all at once.
        headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"},
    )


@router.get("/metrics", dependencies=[Depends(_check_api_key)])
async def metrics(format: str = "prometheus") -> Response:
    """Serving metrics: latency percentiles, cost, cache hit rate, route mix."""
    from nepal_law_rag.observability.metrics import get_registry

    registry = get_registry()
    if format == "json":
        return JSONResponse(registry.snapshot())
    return PlainTextResponse(registry.render_prometheus())


@router.post("/feedback", response_model=FeedbackResponse, dependencies=[Depends(_check_api_key)])
async def feedback(
    request: FeedbackRequest, config: AppConfig = Depends(get_config)
) -> FeedbackResponse:
    """Attach a thumbs up/down as a Langfuse score on the request trace."""
    from nepal_law_rag.observability.tracing import attach_feedback_score

    attached = await attach_feedback_score(
        config.settings, request.trace_id, request.score, request.comment
    )
    if not attached:
        raise HTTPException(status_code=404, detail="Trace not found or Langfuse disabled.")
    return FeedbackResponse(trace_id=request.trace_id)
