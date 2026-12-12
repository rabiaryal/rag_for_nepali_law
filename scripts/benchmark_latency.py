"""Latency benchmark: per-stage timings and recall@5, logged as a named experiment.

Measures, over the same questions each time (verified golden_v2, fixed order):
  search_ms     embedding the question + vector search
  rerank_ms     cross-encoder reranking
  retrieval_ms  both together (what the user waits for before generation starts)
  recall@5      section-level, so every speed-up is shown next to what it costs in quality
  first_query_ms  the very first query (includes model loading unless --warmup)
With --llm it also measures generation: time to first token and total (streaming).
Records are appended to reports/benchmarks/latency.json.

Usage: NPL_RAG_QDRANT_COLLECTION=nepal_law_e2 NPL_RAG_GOLDEN=data/eval/golden_v2.jsonl \
       python scripts/benchmark_latency.py --tag L0 --desc "..." --candidates 30
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nepal_law_rag.config import PROJECT_ROOT, load_config
from nepal_law_rag.evals.retrieval_metrics import recall_at_k
from nepal_law_rag.retrieval.retriever import Retriever

GOLDEN = Path(os.environ.get("NPL_RAG_GOLDEN", PROJECT_ROOT / "data/eval/golden_v2.jsonl"))
OUT = PROJECT_ROOT / "reports" / "benchmarks" / "latency.json"


def pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))], 1)


def summary(values: list[float]) -> dict[str, float]:
    return {
        "p50": pct(values, 0.5),
        "p95": pct(values, 0.95),
        "mean": round(statistics.mean(values), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--desc", required=True)
    ap.add_argument("--candidates", type=int, default=30, help="candidates given to the reranker")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--max-length", type=int, default=512, help="reranker input tokens")
    ap.add_argument("--warmup", action="store_true", help="load models before the first query")
    ap.add_argument("--router", choices=["off", "sequential", "parallel"], default="off")
    ap.add_argument("--llm", action="store_true", help="also measure generation (calls the LLM)")
    ap.add_argument("-n", type=int, default=40, help="number of questions")
    args = ap.parse_args()

    config = load_config("dense_rerank")
    config.retrieval.top_k = args.candidates
    config.retrieval.rerank_enabled = not args.no_rerank
    config.retrieval.rerank_max_length = args.max_length
    retriever = Retriever(config)

    golden = [
        g
        for g in map(json.loads, GOLDEN.read_text().splitlines())
        if g.get("label_status") == "verified"
    ][: args.n]

    if args.warmup:
        retriever.warmup()

    search, rerank, total, recalls, first_query_ms = [], [], [], [], None
    router_ms: list[float] = []
    ttft, gen_total, first_word = [], [], []

    llm = answerer = routed = None
    if args.llm or args.router != "off":
        from nepal_law_rag.generation.answerer import Answerer
        from nepal_law_rag.generation.llm import create_llm_client
        from nepal_law_rag.routing import QueryRouter, RoutedRetriever

        llm = create_llm_client(config.llm, api_key=config.settings.llm_api_key)
        answerer = Answerer(config, llm)
        routed = RoutedRetriever(retriever, QueryRouter(llm))

    for i, g in enumerate(golden):
        started = time.perf_counter()
        if args.router != "off":
            assert routed is not None
            outcome = routed.run(
                g["question"], g["language"], top_k=10, parallel=args.router == "parallel"
            )
            chunks = outcome.chunks
            elapsed = (time.perf_counter() - started) * 1000
            router_ms.append(elapsed)
            total.append(elapsed)
            search.append(outcome.search_ms)
            rerank.append(outcome.rerank_ms)
        else:
            result = retriever.retrieve(g["question"], top_k=10)
            chunks = result.chunks
            elapsed = (time.perf_counter() - started) * 1000
            search.append(result.search_ms)
            rerank.append(result.rerank_ms)
            total.append(elapsed)
        if i == 0:
            first_query_ms = round(elapsed, 1)
        recalls.append(
            recall_at_k(
                [
                    {"doc_id": c.payload["doc_id"], "section": c.payload["section_number"]}
                    for c in chunks
                ],
                g["sources"],
                5,
            )
        )
        if args.llm and i < 15 and answerer is not None:
            marks: list[float] = []
            t0 = time.perf_counter()
            answerer.answer(
                g["question"],
                g["language"],
                chunks[:5],
                on_token=lambda _t, m=marks: m.append(time.perf_counter()),
            )
            if marks:
                ttft.append((marks[0] - t0) * 1000)
                gen_total.append((time.perf_counter() - t0) * 1000)
                first_word.append(elapsed + ttft[-1])

    record = {
        "tag": args.tag,
        "description": args.desc,
        "candidates": args.candidates,
        "rerank": not args.no_rerank,
        "rerank_max_length": args.max_length,
        "router": args.router,
        "warmup": args.warmup,
        "n": len(golden),
        "recall@5": round(statistics.mean(recalls), 4),
        "first_query_ms": first_query_ms,
        # drop the first query from steady-state stats: it carries model-load cost
        "search_ms": summary(search[1:]),
        "rerank_ms": summary(rerank[1:]),
        "retrieval_ms": summary(total[1:]),
        **({"router_total_ms": summary(router_ms[1:])} if router_ms else {}),
        **(
            {"ttft_ms": summary(ttft), "time_to_first_word_ms": summary(first_word)} if ttft else {}
        ),
    }
    log = [r for r in (json.loads(OUT.read_text()) if OUT.exists() else []) if r["tag"] != args.tag]
    OUT.write_text(json.dumps([*log, record], ensure_ascii=False, indent=1))
    r = record
    print(
        f"{args.tag}: recall@5={r['recall@5']:.3f} first_query={r['first_query_ms']:.0f}ms "
        f"retrieval p50={r['retrieval_ms']['p50']:.0f} p95={r['retrieval_ms']['p95']:.0f} "
        f"(search p50={r['search_ms']['p50']:.0f}, rerank p50={r['rerank_ms']['p50']:.0f})"
        + (f" | first word p50={r['time_to_first_word_ms']['p50']:.0f}" if ttft else "")
    )


if __name__ == "__main__":
    main()
