"""Rebuild the golden answer key from the law text (not from retrieval).

The original key (data/eval/golden.jsonl) maps most questions to the wrong section
(see reports/benchmarks/label_audit). For every answerable question this script:

  1. shows an LLM the table of contents (section number + title) of the relevant law
     and asks which sections would contain the answer (up to 4 candidates);
  2. verifies each candidate: an LLM reads the full section text and must confirm it
     contains the answer;
  3. keeps verified sections as the gold sources and writes a short reference answer
     from that text.

The retriever is never consulted, so the key cannot favour any retrieval setting.
Questions with no verified section are kept in the file with label_status
"unverifiable" and excluded from scoring. Output: data/eval/golden_v2.jsonl
(the original golden.jsonl is left untouched).
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nepal_law_rag.config import PROJECT_ROOT, load_config
from nepal_law_rag.generation.llm import create_llm_client

PICK = (
    "You help build a test set for a Nepali-law question-answering system. Below is the table "
    "of contents of one law: lines like `28: heading`. Pick up to 4 section numbers whose text "
    "would contain the answer to the QUESTION (a question asking *which article* is answered "
    'by the article that covers the topic). Reply with JSON only: {"sections": ["28", "29"]}.'
)
VERIFY = (
    "Decide whether the SECTION text (it starts with its number and title) contains the "
    "information needed to answer the QUESTION. If the question asks which article/section "
    "covers a topic, the section number and title count as the answer. Reply with JSON only: "
    '{"verdict": "answers" | "partial" | "no"}.'
)
REFERENCE = (
    "Answer the QUESTION in 1-2 sentences using ONLY the SECTION text. Answer in the same "
    "language as the question and quote exact numbers, amounts and periods."
)


def _json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.S)
    return json.loads(match.group(0)) if match else {}


def main() -> None:
    sections: dict[tuple[str, str], list[str]] = defaultdict(list)
    for f in sorted((PROJECT_ROOT / "data" / "processed").glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            if c["section_number"] not in (None, "None"):
                sections[(c["doc_id"], str(c["section_number"]))].append(c["text"])
    toc: dict[str, list[str]] = defaultdict(list)
    for (doc, num), texts in sorted(
        sections.items(), key=lambda kv: (kv[0][0], int(kv[0][1]) if kv[0][1].isdigit() else 0)
    ):
        title = texts[0].strip().splitlines()[0][:80]
        toc[doc].append(f"{num}: {title}")

    config = load_config()
    llm = create_llm_client(config.llm, api_key=config.settings.llm_api_key)
    golden = [
        json.loads(x) for x in (PROJECT_ROOT / "data/eval/golden.jsonl").read_text().splitlines()
    ]

    def section_text(doc: str, num: str) -> str:
        return "\n".join(sections[(doc, num)])[:4000]

    def relabel(g: dict) -> dict:
        out = {k: v for k, v in g.items() if k not in ("sources", "reference")}
        out["sources_v1"] = g["sources"]
        out["reference_v1"] = g.get("reference", "")
        if g["unanswerable"]:
            return {
                **out,
                "sources": g["sources"],
                "reference": g.get("reference", ""),
                "label_status": "unanswerable",
            }
        verified: list[dict] = []
        for doc in dict.fromkeys(s["doc_id"] for s in g["sources"]):
            picked = _json(
                llm.generate(
                    PICK, f"QUESTION: {g['question']}\n\nTABLE OF CONTENTS:\n" + "\n".join(toc[doc])
                ).text
            ).get("sections", [])
            original = [s["section"] for s in g["sources"] if s["doc_id"] == doc]
            for num in dict.fromkeys([str(p) for p in picked][:4] + original):
                if (doc, num) not in sections:
                    continue
                verdict = _json(
                    llm.generate(
                        VERIFY, f"QUESTION: {g['question']}\n\nSECTION:\n{section_text(doc, num)}"
                    ).text
                ).get("verdict")
                if verdict == "answers":
                    verified.append({"doc_id": doc, "section": num})
        if not verified:
            return {**out, "sources": [], "reference": "", "label_status": "unverifiable"}
        body = "\n\n".join(section_text(s["doc_id"], s["section"]) for s in verified[:2])
        reference = llm.generate(
            REFERENCE, f"QUESTION: {g['question']}\n\nSECTION:\n{body}"
        ).text.strip()
        return {**out, "sources": verified, "reference": reference, "label_status": "verified"}

    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(relabel, golden))
    path = PROJECT_ROOT / "data" / "eval" / "golden_v2.jsonl"
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    status: dict[str, int] = defaultdict(int)
    for r in rows:
        status[r["label_status"]] += 1
    changed = sum(
        1
        for r in rows
        if r["label_status"] == "verified"
        and {(s["doc_id"], s["section"]) for s in r["sources"]}
        != {(s["doc_id"], s["section"]) for s in r["sources_v1"]}
    )
    print(
        dict(status),
        "| verified questions whose sections differ from the original key:",
        changed,
        "->",
        path,
    )


if __name__ == "__main__":
    main()
