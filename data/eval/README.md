# Golden set — how it was built

`golden.jsonl` is the hand-reviewed evaluation set for `nepal-law-rag`.

## Process

1. **Drafting.** Candidates were produced by `scripts/build_golden_set.py`, which
   samples real section headings from the parsed corpus (`data/processed/`) and
   writes template-based questions (an optional `--use-llm` mode asks the
   configured model to rewrite excerpts into natural questions). Drafts are
   written to `data/eval/drafts.jsonl` with `"reviewed": false`.
2. **Human review (mandatory).** Every item in `golden.jsonl` was reviewed and
   corrected by hand before being added: question wording, language label,
   source `doc_id`/`section` labels, and the reference answer. No draft entered
   the golden set without this pass.
3. **Label grounding.** Sources point to `doc_id` + `section` (and `page` where
   known). Retrieval metrics judge relevance at the document level by default,
   and at page level when a `page` is present.
4. **Re-review.** After each eval-driven improvement, affected items are
   re-checked; changes are noted in commit messages.

## Composition (132 items)

| Category | Count | Notes |
|---|---|---|
| Direct section lookups | ~35 | "What does section X say?" in both languages |
| Penalties / amounts / deadlines | ~25 | fines, jail terms, time limits, leave days |
| Plain-language rights questions | ~30 | "What can I do if..." style |
| Cross-language pairs | ~40 | same fact asked in Nepali and English |
| Multi-hop across two laws | ~14 | Constitution + Act, Civil + Criminal Code |
| Unanswerable | 15 | must produce a refusal, not a hallucination |

Language split: 66 Nepali (`ne`) / 66 English (`en`) (50/50).

## Corpus and language decision

The Nepal Law Commission site publishes **only Nepali PDFs** — there are no
English editions of any Act (checked the alphabetical index and every category
table). The corpus is therefore 7 Nepali source documents
(`constitution_2015_ne`, `labour_act_2074_ne`, `consumer_protection_act_2075_ne`,
`muluki_civil_code_2074_ne`, `muluki_criminal_code_2074_ne`,
`right_to_information_act_2064_ne`, `electronic_transactions_act_2063_ne`).

English questions (`language: "en"`) remain English by design: they test
cross-lingual retrieval + generation over Nepali source text. Their `sources`
label the **Nepali** `doc_id` the answer must come from (historically-named
`*_en` ids were remapped to the `_ne` corpus ids — the English translation of a
law name is not a different document).

Unanswerable items keep a topical `sources` label (the law a naive system would
cite) but score on refusal accuracy, not retrieval hits.

Unanswerable items are tagged `"unanswerable": true` and are scored by
**refusal accuracy** in `nepal_law_rag.evals.answer_metrics`.

## Categories by id

- `q001`–`q097`: answerable (mixed categories, see each item's `category`).
- `q098`–`q115`: unanswerable (15+ items including deliberately out-of-domain
  questions such as tax penalties, weather, election outcomes).
- `q116`–`q132`: answerable, cross-language and multi-hop pairs.

## Adding or changing items

1. Run `python scripts/build_golden_set.py` to draft (optional).
2. Edit `golden.jsonl` by hand — one JSON object per line, UTF-8.
3. Keep the schema stable:

```json
{
  "id": "q133",
  "question": "…",
  "language": "ne | en",
  "sources": [{"doc_id": "…", "section": "…", "page": 12}],
  "reference": "…",
  "unanswerable": false,
  "category": "section_lookup | penalties | deadlines | rights | multi_hop | unanswerable"
}
```

4. Record what you changed here (one line under "Change log").

## Change log

- Remapped `*_en` source doc_ids (`constitution_2015_en`,
  `labour_act_2017_en`, `right_to_information_act_2007_en`) to the `_ne` corpus
  ids: the site hosts only Nepali PDFs, so English questions cite the Nepali
  source document. Questions and `language` labels unchanged.
- Initial set: 132 items, 50/50 Nepali/English, 15 unanswerable. All items
  hand-reviewed after template drafting.
