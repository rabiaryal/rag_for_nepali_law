"""Configuration loading: YAML files merged with environment variables.

Precedence (highest wins): environment variables > experiment YAML > base YAML > defaults.
All settings are reachable through ``NPL_RAG_*`` environment variables via pydantic-settings.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


class ChunkingConfig(BaseModel):
    """Structure-aware chunking parameters."""

    target_tokens: int = 500
    overlap_tokens: int = 80
    min_tokens: int = 40
    # If a single legal section exceeds this, it is split with overlap.
    max_section_tokens: int = 1200


class RetrievalConfig(BaseModel):
    """Retrieval pipeline parameters, overridable per experiment."""

    mode: Literal["dense", "sparse", "hybrid"] = "hybrid"
    top_k: int = 10
    fetch_k: int = 40
    rerank_enabled: bool = True
    rerank_top_k: int = 5
    # Tokens per (query, chunk) pair the reranker reads; shorter is faster.
    rerank_max_length: int = 512
    rrf_k: int = 60
    # Weight of keyword search vs dense search when fusing ranks (1.0 = equal).
    sparse_weight: float = 1.0
    score_threshold: float | None = None
    # Metadata filters applied to every query unless overridden at request time.
    filters: dict[str, Any] = Field(default_factory=dict)


class RoutingConfig(BaseModel):
    """Query routing + tool-driven retrieval (off unless an experiment enables it)."""

    enabled: bool = False
    max_tool_calls: int = 4
    max_sub_queries: int = 3
    max_context_chunks: int = 8


class ServingConfig(BaseModel):
    """Production controls for the HTTP API."""

    cache_enabled: bool = True
    cache_ttl_s: float = 3600.0
    cache_max_entries: int = 256
    # Hard stop when today's LLM spend reaches this (0 disables the guard).
    daily_budget_usd: float = 0.0


class LLMConfig(BaseModel):
    provider: str = "openai"
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout_s: float = 60.0
    max_retries: int = 3
    input_cost_per_1m: float = 0.15
    output_cost_per_1m: float = 0.60


class EvalThresholds(BaseModel):
    """Quality gates. The CI eval workflow fails when a metric falls below these."""

    min_recall_at_5: float = 0.55
    min_mrr: float = 0.45
    min_ndcg_at_10: float = 0.45
    min_faithfulness: float = 0.70
    min_answer_correctness: float = 0.55
    min_context_precision: float = 0.50
    min_refusal_accuracy: float = 0.80
    max_p95_latency_s: float = 30.0


class Settings(BaseSettings):
    """Runtime settings sourced from environment (``NPL_RAG_*``) and YAML."""

    model_config = SettingsConfigDict(
        env_prefix="NPL_RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["dev", "test", "prod"] = "dev"
    api_key: str = "change-me-local-api-key"

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "nepal_law"

    embedder_name: str = "BAAI/bge-m3"
    reranker_name: str = "BAAI/bge-reranker-v2-m3"

    llm_provider: str = "openai"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_input_cost_per_1m: float = 0.15
    llm_output_cost_per_1m: float = 0.60

    langfuse_enabled: bool = False
    langfuse_host: str = "http://localhost:3000"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""

    ui_api_url: str = "http://localhost:8000"

    config_name: str = "base"

    @field_validator("qdrant_url", "langfuse_host", "llm_base_url")
    @classmethod
    def _strip_trailing_slash(cls, v: str) -> str:
        return v.rstrip("/")


class AppConfig(BaseModel):
    """Fully merged application configuration."""

    settings: Settings = Field(default_factory=Settings)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    serving: ServingConfig = Field(default_factory=ServingConfig)
    thresholds: EvalThresholds = Field(default_factory=EvalThresholds)
    prompt_version: str = "v1"
    experiment: str = "base"


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a mapping, got {type(data).__name__}")
    return data


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base`` (override wins)."""
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _env_overrides() -> dict[str, Any]:
    """Map selected ``NPL_RAG_*`` env vars onto YAML keys so env always wins."""
    mapping: dict[str, tuple[str, ...]] = {
        "NPL_RAG_EMBEDDER_NAME": ("embedder_name",),
        "NPL_RAG_RERANKER_NAME": ("reranker_name",),
        "NPL_RAG_LLM_MODEL": ("llm", "model"),
        "NPL_RAG_LLM_BASE_URL": ("llm", "base_url"),
        "NPL_RAG_LLM_PROVIDER": ("llm", "provider"),
        "NPL_RAG_LLM_INPUT_COST_PER_1M": ("llm", "input_cost_per_1m"),
        "NPL_RAG_LLM_OUTPUT_COST_PER_1M": ("llm", "output_cost_per_1m"),
        "NPL_RAG_LANGFUSE_ENABLED": ("langfuse", "enabled"),
    }
    overrides: dict[str, Any] = {}
    for env_key, path in mapping.items():
        raw = os.environ.get(env_key)
        if raw is None:
            continue
        value: Any = raw
        if env_key.endswith(("_COST_PER_1M",)):
            value = float(raw)
        elif env_key == "NPL_RAG_LANGFUSE_ENABLED":
            value = raw.lower() in {"1", "true", "yes", "on"}
        node = overrides
        for part in path[:-1]:
            node = node.setdefault(part, {})
        node[path[-1]] = value
    return overrides


def load_config(experiment: str | None = None, base: str = "base") -> AppConfig:
    """Load ``configs/base.yaml`` merged with an optional experiment overlay.

    ``experiment`` may be a bare name (``hybrid_rerank``) or a path to a yaml file.
    Environment variables are applied last and win over file values.
    """
    base_data = _load_yaml(CONFIG_DIR / f"{base}.yaml")

    if experiment:
        exp_path = Path(experiment)
        if not exp_path.suffix:
            exp_path = CONFIG_DIR / "experiments" / f"{experiment}.yaml"
        exp_data = _load_yaml(exp_path)
        merged = _deep_merge(base_data, exp_data)
        experiment_name = exp_path.stem
    else:
        merged = base_data
        experiment_name = base

    merged = _deep_merge(merged, _env_overrides())

    # Settings (env-backed) are constructed separately; they already read the environment.
    settings = Settings()
    # Allow YAML to carry non-env settings such as the collection name.
    if "qdrant_collection" in merged:
        settings.qdrant_collection = str(merged["qdrant_collection"])

    langfuse_cfg = merged.get("langfuse", {})
    if isinstance(langfuse_cfg, dict) and "enabled" in langfuse_cfg:
        settings.langfuse_enabled = bool(langfuse_cfg["enabled"])

    cfg = AppConfig(
        settings=settings,
        chunking=ChunkingConfig(**merged.get("chunking", {})),
        retrieval=RetrievalConfig(**merged.get("retrieval", {})),
        llm=LLMConfig(
            **{
                **merged.get("llm", {}),
                "base_url": settings.llm_base_url,
                "model": settings.llm_model,
                "provider": settings.llm_provider,
                "input_cost_per_1m": settings.llm_input_cost_per_1m,
                "output_cost_per_1m": settings.llm_output_cost_per_1m,
            }
        ),
        routing=RoutingConfig(**merged.get("routing", {})),
        serving=ServingConfig(**merged.get("serving", {})),
        thresholds=EvalThresholds(**merged.get("thresholds", {})),
        prompt_version=str(merged.get("prompt_version", "v1")),
        experiment=experiment_name,
    )
    return cfg


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """Cached default configuration (experiment selected by ``NPL_RAG_EXPERIMENT``)."""
    return load_config(os.environ.get("NPL_RAG_EXPERIMENT") or None)
