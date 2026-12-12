"""Load test for /ask/stream: throughput, time to first token (TTFT) and error rate.

Sends each golden question once (distinct questions, so the response cache never
answers for us) at a fixed concurrency, and records per level:
  rps          completed requests per second while the level ran
  ttft p50/p95 time until the first streamed token (or the final answer if none)
  total p50/p95 time until the full answer
  errors       share of requests that failed or timed out
Results are appended to reports/benchmarks/load_test.json.

Usage: python scripts/load_test.py --tag S0 --desc "baseline" --url http://localhost:8001 \
           --levels 1,2,4,8 --requests 24
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = Path(os.environ.get("NPL_RAG_GOLDEN", ROOT / "data/eval/golden_v2.jsonl"))
OUT = ROOT / "reports" / "benchmarks" / "load_test.json"


def pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))], 2)


async def one(
    client: httpx.AsyncClient, url: str, question: str, headers: dict[str, str]
) -> tuple[float, float] | None:
    started = time.perf_counter()
    ttft: float | None = None
    try:
        async with client.stream(
            "POST", f"{url}/ask/stream", json={"question": question}, headers=headers, timeout=180
        ) as r:
            if r.status_code != 200:
                return None
            async for line in r.aiter_lines():
                if not line:
                    continue
                event = json.loads(line)
                if event["type"] == "token" and ttft is None:
                    ttft = time.perf_counter() - started
                elif event["type"] == "done":
                    total = time.perf_counter() - started
                    return (ttft if ttft is not None else total), total
                elif event["type"] == "error":
                    return None
    except Exception:
        return None
    return None


async def level(url: str, questions: list[str], concurrency: int, headers: dict[str, str]) -> dict:
    sem = asyncio.Semaphore(concurrency)
    results: list[tuple[float, float] | None] = []

    async with httpx.AsyncClient() as client:

        async def run(q: str) -> None:
            async with sem:
                results.append(await one(client, url, q, headers))

        started = time.perf_counter()
        await asyncio.gather(*(run(q) for q in questions))
        elapsed = time.perf_counter() - started

    ok = [r for r in results if r is not None]
    return {
        "concurrency": concurrency,
        "requests": len(results),
        "errors": round(1 - len(ok) / len(results), 4),
        "rps": round(len(ok) / elapsed, 2),
        "ttft_s": {"p50": pct([r[0] for r in ok], 0.5), "p95": pct([r[0] for r in ok], 0.95)},
        "total_s": {"p50": pct([r[1] for r in ok], 0.5), "p95": pct([r[1] for r in ok], 0.95)},
        "mean_ttft_s": round(statistics.mean([r[0] for r in ok]), 2) if ok else None,
    }


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--desc", required=True)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--levels", default="1,2,4,8")
    ap.add_argument("--requests", type=int, default=24, help="requests per level")
    ap.add_argument("--api-key", default=os.environ.get("NPL_RAG_API_KEY", ""))
    args = ap.parse_args()

    pool = [
        g["question"]
        for g in map(json.loads, GOLDEN.read_text().splitlines())
        if g.get("label_status") == "verified"
    ]
    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    results = []
    offset = 0
    for conc in [int(x) for x in args.levels.split(",")]:
        # Each level gets different questions, so no level is served from the cache.
        qs = [pool[(offset + i) % len(pool)] for i in range(args.requests)]
        offset += args.requests
        r = await level(args.url, qs, conc, headers)
        results.append(r)
        print(
            f"{args.tag} c={conc:2d} rps={r['rps']:5.2f} ttft p50={r['ttft_s']['p50']:.2f}s "
            f"p95={r['ttft_s']['p95']:.2f}s total p95={r['total_s']['p95']:.2f}s errors={r['errors']:.1%}"
        )

    log = [x for x in (json.loads(OUT.read_text()) if OUT.exists() else []) if x["tag"] != args.tag]
    OUT.write_text(
        json.dumps([*log, {"tag": args.tag, "description": args.desc, "levels": results}], indent=1)
    )


if __name__ == "__main__":
    asyncio.run(main())
