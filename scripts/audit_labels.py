"""Check each golden question's gold section against the indexed text.

An LLM sees ONLY the question and the text of the gold section (never retrieval
results, so the audit cannot be tuned to the retriever) and says whether that text
contains the answer. Output: data/eval/label_audit.json  {question_id: {verdict, why}}
verdict: answers | partial | no | missing (gold section not in the index)

Usage: python scripts/audit_labels.py [--processed data/processed]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nepal_law_rag.config import PROJECT_ROOT, load_config
from nepal_law_rag.generation.llm import create_llm_client

PROMPT = (
    "You check test-set labels for a legal question-answering system. Given a QUESTION and "
    "the TEXT of one section of a Nepali law, decide whether the TEXT contains the information "
    'needed to answer the QUESTION. Reply with JSON only: {"verdict": "answers" | "partial" | '
    '"no", "why": "<=15 words"}. "answers" = the text states the answer; "partial" = related '
    'but incomplete; "no" = the text does not address the question.'
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", default=str(PROJECT_ROOT / "data" / "processed"))
    args = parser.parse_args()

    text_by_section: dict[tuple[str, str], list[str]] = {}
    for f in Path(args.processed).glob("*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            text_by_section.setdefault((c["doc_id"], str(c["section_number"])), []).append(
                c["text"]
            )

    config = load_config()
    llm = create_llm_client(config.llm, api_key=config.settings.llm_api_key)
    golden = [
        g
        for g in map(json.loads, (PROJECT_ROOT / "data/eval/golden.jsonl").read_text().splitlines())
        if not g["unanswerable"]
    ]

    def audit(g: dict) -> tuple[str, dict]:
        texts = [
            t for s in g["sources"] for t in text_by_section.get((s["doc_id"], s["section"]), [])
        ]
        if not texts:
            return g["id"], {"verdict": "missing", "why": "gold section not in index"}
        body = "\n\n".join(texts)[:4000]
        out = llm.generate(PROMPT, f"QUESTION: {g['question']}\n\nTEXT:\n{body}").text
        try:
            data = json.loads(re.search(r"\{.*\}", out, re.S).group(0))  # type: ignore[union-attr]
            return g["id"], {"verdict": data["verdict"], "why": data.get("why", "")}
        except Exception:
            return g["id"], {"verdict": "error", "why": out[:80]}

    with ThreadPoolExecutor(8) as pool:
        results = dict(pool.map(audit, golden))
    out_path = PROJECT_ROOT / "data" / "eval" / "label_audit.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    counts: dict[str, int] = {}
    for v in results.values():
        counts[v["verdict"]] = counts.get(v["verdict"], 0) + 1
    print(counts, "->", out_path)


if __name__ == "__main__":
    main()
