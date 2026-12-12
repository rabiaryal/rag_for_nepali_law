"""Run the evaluation suite against one or more pipeline configurations.

Usage:
    python scripts/run_eval.py --config configs/experiments/hybrid_rerank.yaml
    python scripts/run_eval.py --compare            # all experiment configs, one table
    python scripts/run_eval.py --config X.yaml --subset 20   # first 20 questions (quick check)
    python scripts/run_eval.py --config X.yaml --retrieval-only   # no LLM key needed
    python scripts/run_eval.py --config X.yaml --fake-llm    # offline wiring smoke test

Writes reports/eval_<date>_<config>.md and .json. Never invents numbers: metrics
are computed only from what the run actually produced; metrics that could not be
computed (e.g. Ragas without an API key) are reported as null.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nepal_law_rag.config import PROJECT_ROOT, load_config
from nepal_law_rag.evals.answer_metrics import aggregate_latency_cost, compute_answer_metrics
from nepal_law_rag.evals.report import (
    EvalResult,
    evaluate_thresholds,
    render_comparison,
    write_report,
)
from nepal_law_rag.evals.retrieval_metrics import compute_retrieval_metrics
from nepal_law_rag.generation.answerer import Answerer, AnswerResult, _refusal_text
from nepal_law_rag.generation.llm import create_llm_client
from nepal_law_rag.observability import tracing
from nepal_law_rag.retrieval.retriever import Retriever
from nepal_law_rag.routing import QueryRouter, RoutedRetriever

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("run_eval")

# NPL_RAG_GOLDEN=data/eval/golden_v2.jsonl selects the rebuilt answer key.
GOLDEN_PATH = Path(
    os.environ.get("NPL_RAG_GOLDEN", PROJECT_ROOT / "data" / "eval" / "golden.jsonl")
)
REPORTS_DIR = PROJECT_ROOT / "reports"
EXPERIMENTS_DIR = PROJECT_ROOT / "configs" / "experiments"


def load_golden(
    path: Path = GOLDEN_PATH, subset: int | None = None, language: str | None = None
) -> list[dict[str, Any]]:
    """Load the hand-reviewed golden set."""
    if not path.exists():
        raise FileNotFoundError(
            f"Golden set not found at {path}. Create it with scripts/build_golden_set.py "
            "and review every item by hand (see data/eval/README.md)."
        )
    items = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and '"label_status": "unverifiable"' not in line
    ]
    if language:
        items = [i for i in items if i.get("language") == language]
    if subset:
        items = items[:subset]
    return items


def run_one(
    config_path: str | None,
    subset: int | None = None,
    language: str | None = None,
    fake_llm: bool = False,
    retrieval_only: bool = False,
) -> EvalResult:
    """Evaluate a single configuration end to end."""
    if fake_llm and retrieval_only:
        raise ValueError("--fake-llm and --retrieval-only are mutually exclusive")
    config = load_config(config_path)
    logger.info("Evaluating config: %s", config.experiment)
    if fake_llm:
        logger.warning(
            "FAKE LLM in use: answer texts are synthetic. Retrieval metrics are real; "
            "answer-quality metrics are NOT meaningful for this run."
        )
    elif retrieval_only:
        logger.warning(
            "Retrieval-only mode: answer generation and answer metrics are "
            "skipped (reported as null)."
        )

    golden = load_golden(subset=subset, language=language)
    retriever = Retriever(config)
    llm = create_llm_client(config.llm, api_key=config.settings.llm_api_key, fake=fake_llm)
    answerer = Answerer(config, llm)
    routed = (
        RoutedRetriever(
            retriever,
            QueryRouter(llm, max_sub_queries=config.routing.max_sub_queries),
            max_tool_calls=config.routing.max_tool_calls,
            max_context_chunks=max(10, config.routing.max_context_chunks),
        )
        if config.routing.enabled
        else None
    )
    route_counts: dict[str, int] = {}

    retrieval_inputs: list[dict[str, Any]] = []
    answer_samples: list[dict[str, Any]] = []
    refusal_samples: list[dict[str, Any]] = []
    latencies: list[float] = []
    costs: list[float] = []

    dataset_run = tracing.log_dataset_run(
        config.settings,
        dataset_name="nepal-law-golden",
        run_name=f"{config.experiment}_{time.strftime('%Y%m%d_%H%M%S')}",
        metadata={"experiment": config.experiment, "prompt_version": config.prompt_version},
    )

    for item in golden:
        question = str(item["question"])
        language_code = str(item.get("language", "en"))
        gold = item.get("sources", item.get("gold", []))
        expected_refusal = bool(item.get("unanswerable", False))

        started = time.perf_counter()
        # Score retrieval on a top-10 list (recall@10 / nDCG@10 need 10 results even
        # when the reranker would normally keep fewer); generation gets the configured size.
        scoring_k = max(10, config.retrieval.rerank_top_k)
        router_refused = False
        router_usage = None
        if routed is not None:
            outcome = routed.run(question, language_code, top_k=scoring_k)
            all_chunks = outcome.chunks
            router_refused = outcome.refused
            router_usage = outcome.decision.usage
            route_counts[outcome.decision.route.value] = (
                route_counts.get(outcome.decision.route.value, 0) + 1
            )
            context_k = config.routing.max_context_chunks
        else:
            all_chunks = retriever.retrieve(query=question, top_k=scoring_k).chunks
            context_k = (
                config.retrieval.rerank_top_k
                if config.retrieval.rerank_enabled
                else config.retrieval.top_k
            )
        context_chunks = all_chunks[:context_k]
        latency_ms = (time.perf_counter() - started) * 1000

        # Unanswerable questions have no true source: exclude them from retrieval scoring.
        if not expected_refusal:
            retrieval_inputs.append(
                {
                    "retrieved": [
                        {
                            "doc_id": c.payload.get("doc_id"),
                            "page": c.payload.get("page"),
                            "section": c.payload.get("section_number"),
                        }
                        for c in all_chunks
                    ],
                    "gold": gold,
                    "language": language_code,
                }
            )

        if retrieval_only:
            latencies.append(latency_ms)  # latency = retrieval only in this mode
        else:
            if router_refused:
                answer_result = AnswerResult(answer=_refusal_text(language_code), refused=True)
            else:
                answer_result = answerer.answer(
                    question=question, language=language_code, retrieved=context_chunks
                )

            if expected_refusal:
                refusal_samples.append(
                    {
                        "expected_refusal": True,
                        "refused": answer_result.refused,
                        "language": language_code,
                        "question": question,
                    }
                )
            else:
                answer_samples.append(
                    {
                        "question": question,
                        "answer": answer_result.answer,
                        "contexts": [c.text for c in context_chunks],
                        "reference": str(item.get("reference", "")),
                        "language": language_code,
                    }
                )

            # End-to-end latency/cost: retrieval (+routing) + generation + router LLM call.
            llm_ms = answer_result.usage.latency_ms if answer_result.usage else 0.0
            # (router LLM time is already inside latency_ms: routing runs in the timed block)
            latencies.append(latency_ms + llm_ms)
            prompt_tok = (answer_result.usage.prompt_tokens if answer_result.usage else 0) + (
                router_usage.prompt_tokens if router_usage else 0
            )
            completion_tok = (
                answer_result.usage.completion_tokens if answer_result.usage else 0
            ) + (router_usage.completion_tokens if router_usage else 0)
            costs.append(llm.cost_usd(prompt_tok, completion_tok))

        if dataset_run is not None:
            try:
                dataset_run.log(
                    input={"question": question},
                    output={"answer": "" if retrieval_only else answer_result.answer},
                    metadata={"latency_ms": latency_ms},
                )
            except Exception:
                logger.debug("dataset run log failed", exc_info=True)

    if route_counts:
        logger.info("Route mix for %s: %s", config.experiment, route_counts)
    retrieval_metrics = compute_retrieval_metrics(retrieval_inputs)
    answer_metrics = compute_answer_metrics(
        answer_samples, refusal_samples, config.llm, config.settings.llm_api_key
    )
    performance = aggregate_latency_cost(latencies, costs, total_queries=len(golden))

    thresholds = config.thresholds.model_dump()
    suffix = " (fake-llm)" if fake_llm else (" (retrieval-only)" if retrieval_only else "")
    result = EvalResult(
        config_name=config.experiment + suffix,
        retrieval=retrieval_metrics,
        answers=answer_metrics,
        performance=performance,
        thresholds=thresholds,
        sample_count=len(golden),
    )
    result.gate_passed, result.gate_failures = evaluate_thresholds(result, thresholds)
    return result


def run_compare(
    subset: int | None = None, fake_llm: bool = False, retrieval_only: bool = False
) -> list[EvalResult]:
    """Evaluate every config in configs/experiments/ and return the results."""
    paths = sorted(EXPERIMENTS_DIR.glob("*.yaml"))
    if not paths:
        raise FileNotFoundError(f"No experiment configs in {EXPERIMENTS_DIR}")
    results = [
        run_one(str(p), subset=subset, fake_llm=fake_llm, retrieval_only=retrieval_only)
        for p in paths
    ]
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default=None, help="Path to an experiment yaml")
    parser.add_argument(
        "--compare", action="store_true", help="Run all experiment configs and print one table"
    )
    parser.add_argument(
        "--subset", type=int, default=None, help="Only the first N questions (quick check)"
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        choices=["ne", "en"],
        help="Filter golden set by language",
    )
    parser.add_argument(
        "--fake-llm",
        action="store_true",
        help="Offline smoke test: synthetic answers (reports are tagged 'fake-llm')",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Skip answer generation; answer metrics reported as null (no LLM key needed)",
    )
    args = parser.parse_args()

    if args.compare:
        results = run_compare(
            subset=args.subset, fake_llm=args.fake_llm, retrieval_only=args.retrieval_only
        )
        table = render_comparison(results)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        out = REPORTS_DIR / f"eval_{results[0].generated_at}_comparison.md"
        out.write_text(table, encoding="utf-8")
        print(table)
        print(f"\nWrote {out}")
        failed = [r for r in results if not r.gate_passed]
        if failed:
            logger.error("Gate failed for: %s", ", ".join(r.config_name for r in failed))
            raise SystemExit(1)
        return

    result = run_one(
        args.config,
        subset=args.subset,
        language=args.language,
        fake_llm=args.fake_llm,
        retrieval_only=args.retrieval_only,
    )
    md_path, json_path = write_report(result, REPORTS_DIR)
    print(md_path.read_text(encoding="utf-8"))
    print(f"\nWrote {md_path} and {json_path}")
    if not result.gate_passed:
        logger.error("Gate FAILED: %s", "; ".join(result.gate_failures))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
