"""Evaluate the query router.

Three measurements, all against hand-labelled data:
  1. route accuracy on data/eval/routing_probes.jsonl (chitchat / out_of_scope /
     law_lookup / multi_doc), reported per route;
  2. doc-filter safety on the golden set: when the router restricts search to laws,
     the gold law must be inside that filter (a wrong filter makes the answer
     unreachable, so this must be ~1.0);
  3. section-extraction accuracy on golden questions that name a section.

Golden mapping for route accuracy: ``multi_hop`` -> multi_doc is NOT forced (many
multi-hop questions stay inside one law), so golden items only feed (2) and (3).

Usage: python scripts/run_routing_eval.py [--rules-only]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nepal_law_rag.config import PROJECT_ROOT, load_config
from nepal_law_rag.generation.llm import create_llm_client
from nepal_law_rag.routing.router import QueryRouter, Route

PROBES = PROJECT_ROOT / "data" / "eval" / "routing_probes.jsonl"
GOLDEN = PROJECT_ROOT / "data" / "eval" / "golden.jsonl"


def _load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rules-only", action="store_true", help="no LLM: rules + fallback only")
    parser.add_argument("--experiment", default="agentic")
    args = parser.parse_args()

    config = load_config(args.experiment)
    llm = None if args.rules_only else create_llm_client(config.llm, config.settings.llm_api_key)
    router = QueryRouter(llm, max_sub_queries=config.routing.max_sub_queries)

    probes = _load(PROBES)
    per_route: dict[str, list[bool]] = defaultdict(list)
    confusion: Counter[tuple[str, str]] = Counter()
    misses: list[str] = []
    tokens = [0, 0]
    latencies: list[float] = []
    for p in probes:
        started = time.perf_counter()
        d = router.route(p["question"])
        latencies.append((time.perf_counter() - started) * 1000)
        if d.usage:
            tokens[0] += d.usage.prompt_tokens
            tokens[1] += d.usage.completion_tokens
        ok = d.route.value == p["expected_route"]
        per_route[p["expected_route"]].append(ok)
        confusion[(p["expected_route"], d.route.value)] += 1
        if not ok:
            misses.append(
                f'- "{p["question"]}": expected {p["expected_route"]}, got {d.route.value}'
            )
    total_ok = sum(sum(v) for v in per_route.values())

    golden = [g for g in _load(GOLDEN) if not g.get("unanswerable")]
    filtered = safe = 0
    sec_expected = sec_ok = 0
    wrongly_refused = 0
    for g in golden:
        d = router.route(g["question"], g.get("language", "en"))
        if d.route in (Route.OUT_OF_SCOPE, Route.CHITCHAT):
            wrongly_refused += 1
        gold_docs = {s["doc_id"] for s in g["sources"]}
        if d.doc_ids:
            filtered += 1
            safe += int(bool(gold_docs & set(d.doc_ids)))
        gold_sections = {s["section"] for s in g["sources"]}
        if d.section_refs:
            sec_expected += 1
            sec_ok += int(any(r.section in gold_sections for r in d.section_refs))

    lines = [
        f"# Routing eval ({'rules-only' if args.rules_only else config.llm.model})",
        "",
        f"- route accuracy: **{total_ok}/{len(probes)} = {total_ok / len(probes):.3f}**",
    ]
    for route, oks in sorted(per_route.items()):
        lines.append(f"  - {route}: {sum(oks)}/{len(oks)}")
    lines += [
        f"- answerable golden questions wrongly refused by router: "
        f"**{wrongly_refused}/{len(golden)}**",
        f"- doc-filter safety (gold law inside filter): **{safe}/{filtered}**"
        + (f" = {safe / filtered:.3f}" if filtered else ""),
        f"- section-ref hits (extracted section is a gold section): **{sec_ok}/{sec_expected}**"
        + (f" = {sec_ok / sec_expected:.3f}" if sec_expected else ""),
        f"- router tokens on probes: {tokens[0]} in / {tokens[1]} out; "
        f"mean routing latency {sum(latencies) / len(latencies):.0f} ms",
        "",
        "## Misses",
        *(misses or ["none"]),
        "",
        "## Confusion (expected -> predicted)",
        *(f"- {e} -> {p}: {n}" for (e, p), n in sorted(confusion.items())),
    ]
    report = "\n".join(lines) + "\n"
    out = (
        PROJECT_ROOT
        / "reports"
        / f"routing_eval_{time.strftime('%Y-%m-%d')}{'_rules' if args.rules_only else ''}.md"
    )
    out.write_text(report, encoding="utf-8")
    print(report)
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
