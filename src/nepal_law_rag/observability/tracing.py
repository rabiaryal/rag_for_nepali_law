"""Langfuse tracing: one trace per /ask, spans for embed/retrieve/rerank/generate.

All Langfuse calls are best-effort: when Langfuse is disabled or unreachable,
every function here becomes a no-op so the API keeps serving.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from nepal_law_rag.config import Settings

logger = logging.getLogger(__name__)

_client: Any = None
_client_settings_key: tuple[str, str, str] | None = None


def _make_client(settings: Settings) -> Any:
    from langfuse import Langfuse

    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
    )


def get_client(settings: Settings) -> Any:
    """Return a cached Langfuse client, or None when tracing is disabled."""
    global _client, _client_settings_key
    if not settings.langfuse_enabled:
        return None
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        logger.debug("Langfuse enabled but keys missing; tracing disabled")
        return None
    key = (settings.langfuse_public_key, settings.langfuse_secret_key, settings.langfuse_host)
    if _client is None or _client_settings_key != key:
        _client = _make_client(settings)
        _client_settings_key = key
    return _client


def reset_client() -> None:
    """Drop the cached client (tests swap settings between cases)."""
    global _client, _client_settings_key
    _client = None
    _client_settings_key = None


@dataclass
class TraceHandle:
    """Wraps a Langfuse trace; no-ops when disabled."""

    client: Any = None
    trace: Any = None
    started: float = field(default_factory=time.perf_counter)

    @property
    def trace_id(self) -> str | None:
        if self.trace is None:
            return None
        return str(getattr(self.trace, "id", None) or "")

    @contextmanager
    def span(self, name: str, **metadata: Any) -> Iterator[Any]:
        """Context manager span; yields a handle that accepts output recording."""
        if self.trace is None:
            yield _NullSpan()
            return
        try:
            span = self.trace.span(name=name, metadata=metadata or None)
        except Exception:
            logger.exception("Failed to start span %s", name)
            yield _NullSpan()
            return
        try:
            yield span
        except Exception:
            try:
                span.end(status="ERROR")
            except Exception:
                pass
            raise
        finally:
            try:
                span.end()
            except Exception:
                logger.exception("Failed to end span %s", name)

    def score(self, name: str, value: float, comment: str | None = None) -> None:
        if self.client is None or self.trace is None:
            return
        try:
            self.client.create_score(
                trace_id=self.trace_id,
                name=name,
                value=value,
                comment=comment,
            )
        except Exception:
            logger.exception("Failed to create score %s", name)

    def update(self, **kwargs: Any) -> None:
        if self.trace is None:
            return
        try:
            self.trace.update(**kwargs)
        except Exception:
            logger.exception("Failed to update trace")

    def flush(self) -> None:
        if self.client is None:
            return
        try:
            self.client.flush()
        except Exception:
            logger.debug("Langfuse flush failed", exc_info=True)


class _NullSpan:
    """Span stand-in used when tracing is disabled."""

    def __getattr__(self, name: str) -> Any:
        def _noop(*args: Any, **kwargs: Any) -> None:
            return None

        return _noop


def start_trace(
    settings: Settings,
    name: str = "ask",
    input: dict[str, Any] | None = None,
    session_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> TraceHandle:
    """Start a top-level trace for one request (no-op when disabled)."""
    client = get_client(settings)
    if client is None:
        return TraceHandle(client=None, trace=None)
    try:
        trace = client.start_trace(
            name=name,
            input=input,
            session_id=session_id,
            metadata=metadata,
        )
        return TraceHandle(client=client, trace=trace)
    except Exception:
        logger.exception("Failed to start Langfuse trace")
        return TraceHandle(client=None, trace=None)


async def attach_feedback_score(
    settings: Settings,
    trace_id: str,
    score: int,
    comment: str | None = None,
) -> bool:
    """Attach a user thumbs up/down (1/0) as a Langfuse score on the trace."""
    client = get_client(settings)
    if client is None:
        return False
    try:
        client.create_score(
            trace_id=trace_id,
            name="user_feedback",
            value=float(score),
            comment=comment,
        )
        client.flush()
        return True
    except Exception:
        logger.exception("Failed to attach feedback to trace %s", trace_id)
        return False


def log_dataset_run(
    settings: Settings,
    dataset_name: str,
    run_name: str,
    metadata: dict[str, Any] | None = None,
) -> Any:
    """Open a Langfuse dataset run for an eval experiment (no-op when disabled)."""
    client = get_client(settings)
    if client is None:
        return None
    try:
        client.create_dataset(name=dataset_name)
        return client.create_dataset_run(
            name=run_name,
            dataset_name=dataset_name,
            metadata=metadata,
        )
    except Exception:
        logger.exception("Failed to create dataset run %s", run_name)
        return None
