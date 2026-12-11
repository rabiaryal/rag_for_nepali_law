"""Pydantic schemas for the HTTP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    """A single sourced citation supporting the answer."""

    doc_id: str
    law_name: str
    law_name_en: str | None = None
    section_number: str | None = None
    part: str | None = None
    chapter: str | None = None
    page: int | None = None
    language: str
    source_url: str | None = None
    snippet: str = ""
    score: float | None = None


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    language: Literal["ne", "en", "auto"] = "auto"
    top_k: int | None = Field(default=None, ge=1, le=50)
    filters: dict[str, Any] | None = None
    include_trace: bool = True


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    language: str
    refused: bool = False
    latency_ms: float
    usage: TokenUsage
    trace_id: str | None = None
    experiment: str
    prompt_version: str
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    route: str | None = None
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    cached: bool = False


class FeedbackRequest(BaseModel):
    trace_id: str
    score: int = Field(..., ge=0, le=1)
    comment: str | None = None


class FeedbackResponse(BaseModel):
    status: str = "ok"
    trace_id: str


class HealthResponse(BaseModel):
    status: str
    version: str
    qdrant_reachable: bool
    experiment: str
