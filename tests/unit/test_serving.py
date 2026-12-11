from __future__ import annotations

import time

from nepal_law_rag.api.cache import ResponseCache, cache_key
from nepal_law_rag.observability.metrics import MetricsRegistry


def test_cache_key_normalizes_whitespace_and_case() -> None:
    a = cache_key("  What  is Article 17? ", "en", "base", "v1", None)
    b = cache_key("what is article 17?", "en", "base", "v1", None)
    assert a == b
    assert a != cache_key("what is article 17?", "en", "base", "v2", None)


def test_cache_ttl_and_lru() -> None:
    cache = ResponseCache(maxsize=2, ttl_s=0.05)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("c", 3)  # evicts a
    assert cache.get("a") is None
    assert cache.get("c") == 3
    time.sleep(0.06)
    assert cache.get("c") is None


def test_metrics_snapshot_and_prometheus() -> None:
    reg = MetricsRegistry()
    for ms in (10, 20, 30, 40, 100):
        reg.record(ms, cost_usd=0.001, tokens=100, route="law_lookup")
    reg.record(1, cached=True, refused=True)
    snap = reg.snapshot()
    assert snap["requests"] == 6
    assert snap["cache_hit_rate"] == round(1 / 6, 4)
    assert snap["latency_ms"]["p95"] == 100
    assert snap["cost_usd"]["total"] == 0.005
    assert reg.spent_today() == 0.005
    text = reg.render_prometheus()
    assert 'nplrag_route_total{route="law_lookup"} 5' in text
    assert "nplrag_cost_usd_total 0.005" in text


def test_stream_tokens_join_to_full_answer() -> None:
    from nepal_law_rag.config import LLMConfig
    from nepal_law_rag.generation.llm import FakeLLMClient

    tokens: list[str] = []
    result = FakeLLMClient(LLMConfig(), canned="one two three").generate_stream(
        "s", "u", tokens.append
    )
    assert len(tokens) == 3
    assert "".join(tokens).strip() == result.text
