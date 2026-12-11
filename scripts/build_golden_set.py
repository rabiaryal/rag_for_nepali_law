"""Draft golden-set candidates for hand review.

This script only DRAFTS questions. Every candidate must be reviewed and fixed by
a human before it enters data/eval/golden.jsonl — see data/eval/README.md.

It works offline by sampling real section headings from the processed corpus, so
it never hallucinates law names. Optionally, an LLM can rewrite each draft into a
natural question in Nepali or English.

Usage:
    python scripts/build_golden_set.py --out data/eval/drafts.jsonl --per-source 4
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nepal_law_rag.config import PROJECT_ROOT, load_config
from nepal_law_rag.generation.llm import create_llm_client

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("build_golden_set")

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DRAFT_PROMPT = """\
You are drafting evaluation questions for a RAG system over the laws of Nepal.

Read the legal excerpt below and write ONE natural question that it answers.
The answer must be fully determined by the excerpt.

Language: write the question in {"ne" if Nepali else "en"}.
Type: {question_type}

EXCERPT:
{excerpt}

Return only JSON: {{"question": "...", "language": "...", "expected_answer": "..."}}
"""


def _load_chunks() -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for path in sorted(PROCESSED_DIR.glob("*.jsonl")):
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    chunks.append(json.loads(line))
    return chunks


def draft_offline(
    chunks: list[dict[str, Any]], per_source: int, seed: int = 42
) -> list[dict[str, Any]]:
    """Deterministic template drafts from real section metadata (no LLM needed)."""
    rng = random.Random(seed)
    candidates: list[dict[str, Any]] = []

    with_sections = [c for c in chunks if c.get("section_number")]
    sampled = rng.sample(with_sections, min(per_source * 6, len(with_sections)))

    templates_en = [
        "What does section {section} of {law} say?",
        "Which provision of {law} deals with section {section}?",
        "Under {law}, what are the requirements in section {section}?",
    ]
    templates_ne = [
        "{law} को धारा {section} मा के भनिएको छ?",
        "{law} मा धारा {section} अनुसार के हुन्छ?",
        "धारा {section} ({law}) को विषयमा के प्रावधान छ?",
    ]

    for chunk in sampled:
        language = chunk.get("language", "ne")
        templates = templates_ne if language == "ne" else templates_en
        template = rng.choice(templates)
        question = template.format(section=chunk["section_number"], law=chunk["law_name"])
        candidates.append(
            {
                "id": f"draft_{len(candidates) + 1:04d}",
                "question": question,
                "language": language,
                "sources": [
                    {
                        "doc_id": chunk["doc_id"],
                        "page": chunk["page"],
                        "section": chunk["section_number"],
                    }
                ],
                "reference": chunk["text"][:400],
                "unanswerable": False,
                "drafted_by": "template",
                "reviewed": False,
            }
        )
    return candidates


def draft_with_llm(
    chunks: list[dict[str, Any]], per_source: int, api_key: str
) -> list[dict[str, Any]]:
    """Use the configured LLM to turn excerpts into natural questions."""
    config = load_config()
    llm = create_llm_client(config.llm, api_key=api_key)
    rng = random.Random(42)

    question_types = [
        "direct section lookup",
        "penalty / fine / deadline lookup",
        "plain-language rights question",
        "multi-hop across two laws",
    ]

    candidates: list[dict[str, Any]] = []
    for chunk in rng.sample(chunks, min(per_source * 4, len(chunks))):
        language = chunk.get("language", "en")
        prompt = DRAFT_PROMPT.format(
            ne="ne" if language == "ne" else "en",
            question_type=rng.choice(question_types),
            excerpt=chunk["text"][:1500],
        )
        try:
            result = llm.generate(
                system="You draft evaluation questions. Return valid JSON only.",
                user=prompt,
            )
            payload = json.loads(result.text)
        except Exception as exc:
            logger.warning("LLM draft failed for %s: %s", chunk.get("chunk_id"), exc)
            continue
        candidates.append(
            {
                "id": f"draft_{len(candidates) + 1:04d}",
                "question": payload.get("question", ""),
                "language": payload.get("language", language),
                "sources": [{"doc_id": chunk["doc_id"], "page": chunk["page"]}],
                "reference": payload.get("expected_answer", ""),
                "unanswerable": False,
                "drafted_by": "llm",
                "reviewed": False,
            }
        )
    return candidates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=str, default="data/eval/drafts.jsonl")
    parser.add_argument("--per-source", type=int, default=4)
    parser.add_argument(
        "--use-llm", action="store_true", help="Draft questions with the configured LLM"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    chunks = _load_chunks()
    if not chunks:
        logger.error("No processed chunks in %s — run scripts/ingest.py first", PROCESSED_DIR)
        raise SystemExit(1)

    if args.use_llm:
        api_key = load_config().settings.llm_api_key
        if not api_key:
            logger.error("--use-llm requires NPL_RAG_LLM_API_KEY")
            raise SystemExit(1)
        candidates = draft_with_llm(chunks, args.per_source, api_key)
    else:
        candidates = draft_offline(chunks, args.per_source, args.seed)

    out_path = PROJECT_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for item in candidates:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    logger.info("Wrote %d DRAFT candidates to %s", len(candidates), out_path)
    logger.info("These are drafts only — review and fix every item by hand before use.")


if __name__ == "__main__":
    main()
