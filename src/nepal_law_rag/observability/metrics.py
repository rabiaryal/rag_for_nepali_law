"""In-process serving metrics: latency percentiles, cost, cache hits, routes.

Deliberately dependency-free. ``render_prometheus`` emits the text exposition
format so a Prometheus/Grafana stack can scrape ``/metrics`` unchanged; Langfuse
remains the per-request trace store, this is the fleet-level view.
"""

from __future__ import annotations

import threading
import time
from collections import Counter, defaultdict, deque
from typing import Any


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[idx]


class MetricsRegistry:
    def __init__(self, window: int = 1000) -> None:
        self._lock = threading.Lock()
        self._latency_ms: deque[float] = deque(maxlen=window)
        self._cost_by_day: defaultdict[str, float] = defaultdict(float)
        self.requests = 0
        self.errors = 0
        self.refusals = 0
        self.cache_hits = 0
        self.budget_rejections = 0
        self.total_cost_usd = 0.0
        self.total_tokens = 0
        self.routes: Counter[str] = Counter()

    def record(
        self,
        latency_ms: float,
        cost_usd: float = 0.0,
        tokens: int = 0,
        refused: bool = False,
        cached: bool = False,
        route: str | None = None,
    ) -> None:
        with self._lock:
            self.requests += 1
            self._latency_ms.append(latency_ms)
            self.total_cost_usd += cost_usd
            self.total_tokens += tokens
            self._cost_by_day[time.strftime("%Y-%m-%d")] += cost_usd
            self.refusals += int(refused)
            self.cache_hits += int(cached)
            if route:
                self.routes[route] += 1

    def record_error(self) -> None:
        with self._lock:
            self.errors += 1

    def record_budget_rejection(self) -> None:
        with self._lock:
            self.budget_rejections += 1

    def spent_today(self) -> float:
        with self._lock:
            return float(self._cost_by_day[time.strftime("%Y-%m-%d")])

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            lat = list(self._latency_ms)
            n = self.requests
            return {
                "requests": n,
                "errors": self.errors,
                "refusals": self.refusals,
                "cache_hits": self.cache_hits,
                "cache_hit_rate": round(self.cache_hits / n, 4) if n else 0.0,
                "budget_rejections": self.budget_rejections,
                "latency_ms": {
                    "p50": round(_percentile(lat, 0.50), 2),
                    "p95": round(_percentile(lat, 0.95), 2),
                    "p99": round(_percentile(lat, 0.99), 2),
                    "mean": round(sum(lat) / len(lat), 2) if lat else 0.0,
                },
                "cost_usd": {
                    "total": round(self.total_cost_usd, 6),
                    "today": round(float(self._cost_by_day[time.strftime("%Y-%m-%d")]), 6),
                    "per_request": round(self.total_cost_usd / n, 6) if n else 0.0,
                    "per_1k_requests": round(self.total_cost_usd / n * 1000, 4) if n else 0.0,
                },
                "tokens_total": self.total_tokens,
                "routes": dict(self.routes),
            }

    def render_prometheus(self) -> str:
        s = self.snapshot()
        lines = [
            "# TYPE nplrag_requests_total counter",
            f"nplrag_requests_total {s['requests']}",
            "# TYPE nplrag_errors_total counter",
            f"nplrag_errors_total {s['errors']}",
            "# TYPE nplrag_refusals_total counter",
            f"nplrag_refusals_total {s['refusals']}",
            "# TYPE nplrag_cache_hits_total counter",
            f"nplrag_cache_hits_total {s['cache_hits']}",
            "# TYPE nplrag_budget_rejections_total counter",
            f"nplrag_budget_rejections_total {s['budget_rejections']}",
            "# TYPE nplrag_cost_usd_total counter",
            f"nplrag_cost_usd_total {s['cost_usd']['total']}",
            "# TYPE nplrag_tokens_total counter",
            f"nplrag_tokens_total {s['tokens_total']}",
            "# TYPE nplrag_latency_ms gauge",
        ]
        for q in ("p50", "p95", "p99"):
            lines.append(f'nplrag_latency_ms{{quantile="{q}"}} {s["latency_ms"][q]}')
        for route, count in sorted(s["routes"].items()):
            lines.append(f'nplrag_route_total{{route="{route}"}} {count}')
        return "\n".join(lines) + "\n"


_registry = MetricsRegistry()


def get_registry() -> MetricsRegistry:
    return _registry


def reset_registry() -> MetricsRegistry:
    """Fresh registry (tests)."""
    global _registry
    _registry = MetricsRegistry()
    return _registry
