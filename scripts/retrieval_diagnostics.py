"""Measure retrieval quality and log it as a named experiment.

Reports, for dense / sparse / hybrid search *without* reranking:
  * section-level recall@k for k = 1, 5, 10, 20, 50, 100 (the "recall ceiling")
  * law-level recall@5 (is the right law retrieved at all?)
  * the same metrics on the "verified" questions only (gold label confirmed correct)
Appends one record per mode to reports/benchmarks/experiments.json and writes the
missed questions to reports/benchmarks/misses_<tag>.json for failure analysis.

Usage: NPL_RAG_QDRANT_COLLECTION=nepal_law_e1 python scripts/retrieval_diagnostics.py \
           --tag E1 --desc "Chunker: ignore numbered sub-items"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nepal_law_rag.config import PROJECT_ROOT, load_config
from nepal_law_rag.evals.retrieval_metrics import recall_at_k, reciprocal_rank
from nepal_law_rag.retrieval.retriever import Retriever

GOLDEN = Path(os.environ.get("NPL_RAG_GOLDEN", PROJECT_ROOT / "data" / "eval" / "golden.jsonl"))
AUDIT = PROJECT_ROOT / "data" / "eval" / "label_audit.json"
BENCH = PROJECT_ROOT / "reports" / "benchmarks"
KS = (1, 5, 10, 20, 50, 100)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--desc", required=True)
    parser.add_argument("--modes", default="dense,hybrid")
    parser.add_argument("--sparse-weight", type=float, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    config = load_config("dense_only")
    if args.sparse_weight is not None:
        config.retrieval.sparse_weight = args.sparse_weight
    retriever = Retriever(config)
    hybrid = retriever._hybrid
    hybrid.sparse_weight = config.retrieval.sparse_weight

    golden = [
        g
        for g in map(json.loads, GOLDEN.read_text().splitlines())
        if not g["unanswerable"] and g.get("label_status") != "unverifiable"
    ]
    if args.limit:
        golden = golden[: args.limit]
    audit = json.loads(AUDIT.read_text()) if AUDIT.exists() else {}
    verified_ids = (
        {i for i, v in audit.items() if v.get("verdict") == "answers"}
        if GOLDEN.stem == "golden"
        else set()
    )

    BENCH.mkdir(parents=True, exist_ok=True)
    log_path = BENCH / "experiments.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else []
    gold_name = GOLDEN.stem
    log = [
        r
        for r in log
        if not (
            r["tag"] == args.tag
            and r["mode"] in args.modes.split(",")
            and r.get("gold", "golden") == gold_name
        )
    ]

    for mode in args.modes.split(","):
        rows = []
        for g in golden:
            hits = hybrid.retrieve(g["question"], mode=mode, fetch_k=100, top_k=100)
            retrieved = [
                {
                    "doc_id": c.payload.get("doc_id"),
                    "section": c.payload.get("section_number"),
                    "page": c.payload.get("page"),
                }
                for c in hits
            ]
            rows.append((g, retrieved))

        def agg(selection: list) -> dict:
            n = len(selection) or 1
            out = {
                f"recall@{k}": round(
                    sum(recall_at_k(r, g["sources"], k) for g, r in selection) / n, 4
                )
                for k in KS
            }
            law_gold = lambda g: [{"doc_id": s["doc_id"]} for s in g["sources"]]  # noqa: E731
            out["law_recall@5"] = round(
                sum(recall_at_k(r, law_gold(g), 5) for g, r in selection) / n, 4
            )
            out["mrr"] = round(sum(reciprocal_rank(r, g["sources"]) for g, r in selection) / n, 4)
            out["n"] = len(selection)
            return out

        record = {
            "tag": args.tag,
            "description": args.desc,
            "collection": config.settings.qdrant_collection,
            "mode": mode,
            "sparse_weight": config.retrieval.sparse_weight,
            "gold": gold_name,
            "date": time.strftime("%Y-%m-%d"),
            "all": agg(rows),
            "verified": agg([x for x in rows if x[0]["id"] in verified_ids])
            if verified_ids
            else None,
        }
        log.append(record)
        misses = [
            {"id": g["id"], "question": g["question"], "gold": g["sources"], "top5": r[:5]}
            for g, r in rows
            if recall_at_k(r, g["sources"], 5) == 0
        ]
        (BENCH / f"misses_{args.tag}_{mode}.json").write_text(
            json.dumps(misses, ensure_ascii=False, indent=1)
        )
        a = record["all"]
        print(
            f"{args.tag} {mode:6s} n={a['n']} "
            + " ".join(f"r@{k}={a[f'recall@{k}']:.3f}" for k in KS)
            + f" | law@5={a['law_recall@5']:.3f} mrr={a['mrr']:.3f}"
            + (
                f" | verified r@5={record['verified']['recall@5']:.3f} (n={record['verified']['n']})"
                if record["verified"]
                else ""
            )
        )

    log_path.write_text(json.dumps(log, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
