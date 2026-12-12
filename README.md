# nepal-law-rag

Bilingual (Nepali/English) question answering over Nepal's public laws, with citations.

## Contents

- [At a glance](#at-a-glance)
- [The problem](#the-problem)
- [How a request flows](#how-a-request-flows)
- [Results](#results)
  - [Retrieval: what each fix changed](#retrieval-what-each-fix-changed)
  - [Final comparison (best index, rebuilt key)](#final-comparison-best-index-rebuilt-key)
  - [Answer quality (first 40 questions, dense + rerank)](#answer-quality-first-40-questions-dense--rerank)
  - [Query routing](#query-routing)
- [Problems and how each was solved](#problems-and-how-each-was-solved)
  - [1. The test itself was wrong](#1-the-test-itself-was-wrong)
  - [2. The text read from the PDFs was corrupted](#2-the-text-read-from-the-pdfs-was-corrupted)
  - [3. Section headings were lost](#3-section-headings-were-lost)
  - [4. Chunks did not say where they came from](#4-chunks-did-not-say-where-they-came-from)
  - [5. Keyword (hybrid) search made things worse](#5-keyword-hybrid-search-made-things-worse)
  - [6. The reranker costs time and did not help](#6-the-reranker-costs-time-and-did-not-help)
- [Scaling](#scaling)
  - [Requirements](#requirements)
  - [Latency budget (p95, per request)](#latency-budget-p95-per-request)
  - [Method](#method)
  - [Scaling log](#scaling-log)
- [Features](#features)
- [Quickstart](#quickstart)
- [Corpus](#corpus)
  - [Fetching notes (API surprises)](#fetching-notes-api-surprises)
- [Configuration](#configuration)
- [API](#api)
- [Evaluation](#evaluation)
- [Development](#development)
- [License](#license)
- [Glossary](#glossary)
- [Questions for the author](#questions-for-the-author)

## At a glance

> - **What it does:** you ask a question about Nepal's laws in Nepali or English. It answers and cites `Law § Section`, or refuses when the indexed laws don't cover the question. It is for people who need to find what a law says without reading long Nepali PDFs.
> - **Retrieval:** recall@5 is **0.763** against a target of 0.55. (recall@5 = how often the right law section is in the top 5 search results.)
> - **Answers:** faithfulness is **0.84** (answers stick to the sources). Answer correctness is **0.45** against a gate of 0.55, so that check still **fails**.
> - **Most interesting finding:** the test itself was wrong. The answer key was checked against the law text, and only **18 of 114** labels were correct. Fixing the key moved recall@5 from 0.167 to 0.584 on the same index.
> - **Status:** retrieval work is done. Scaling work (speed and load) is in progress; see [Scaling](#scaling).

[↑ Back to top](#contents)

## The problem

Nepal's laws are published as long Nepali-language PDFs: 733 pages across the seven
documents used here, with no official English editions on the source site. Finding the
section that answers a question means knowing which law to open and reading Nepali legal text.

This project lets you ask in Nepali or English and get an answer that cites
`Law § Section`, or a refusal when the indexed laws don't cover the question. Because a
confident wrong answer about the law is harmful, it is built **evaluation-first**: a
golden question set (questions with known correct sections, also called the answer key),
automated metrics and a release gate (a set of minimum scores a build must reach) decide whether it is good enough.

**Current status:** retrieval passes its target (recall@5 **0.76** against 0.55), and answers
are mostly faithful to the sources (0.84). Answer correctness (0.45 against 0.55) is the one
gate still failing. Latency and scaling are the current work (see [Scaling](#scaling)).

[↑ Back to top](#contents)

## How a request flows

The router and the reranker are optional and off in the default setup. (Query routing means
deciding what kind of question this is before searching. A reranker is a second model that
re-orders the top search results.)

```mermaid
flowchart LR
    Q["Question (Nepali or English)"] -.-> R["Router (optional)"]
    Q --> E["Embed the question"]
    R -.->|"answerable"| E
    R -.->|"off-topic"| F["Refusal"]
    E --> S["Dense search in Qdrant"]
    S -.-> K["Rerank (optional)"]
    S --> L["LLM writes the answer"]
    K -.-> L
    L --> A["Answer with citations, or a refusal"]
    F --> A
```

An embedding turns text into a list of numbers so that texts with similar meaning end up close
together. Qdrant is the vector database that stores the embedded chunks (pieces of law text) and finds the closest ones.

[↑ Back to top](#contents)

## Results

![Retrieval recall@5 after each fix](reports/benchmarks/fig2_progress.png)

Terms used in the tables below:

- **recall@5**: the share of questions whose correct law section is among the top 5 results. **recall@10** and **recall@100** are the same with the top 10 and top 100. recall@100 shows whether the right section is retrievable at all.
- **MRR** (mean reciprocal rank): how high the first correct result sits on average. Higher is better.
- **nDCG@10**: a score for how well the top 10 results are ordered, giving more credit to correct results near the top.
- **p95 latency**: 95% of requests finish faster than this time.

### Retrieval: what each fix changed

recall@5 = the share of questions whose correct law section is among the top 5 results.
All rows use the rebuilt answer key (95 verified questions) except the first.

| Step | What changed | recall@5 | recall@100 |
|---|---|---|---|
| Start | Original answer key, text read from the PDFs | 0.044 | |
| OCR | Original answer key, text from OCR | 0.167 | 0.443 |
| **Answer key rebuilt** | Same OCR index, scored fairly | **0.584** | 0.811 |
| **Chunker v2** | Section headings recovered | **0.700** | 0.964 |
| **Context headers** | Law and section name added to each chunk | **0.763** | 0.986 |

**What this means:** every fix raised the score. The largest jump (0.167 to 0.584) came from
correcting how we measure, not from changing the search. The other steps improved the data the search reads.

### Final comparison (best index, rebuilt key)

![Final comparison](reports/benchmarks/fig5_final.png)

| Config | recall@5 | recall@10 | MRR | p95 latency |
|---|---|---|---|---|
| **`dense_only`** | **0.763** | 0.848 | 0.714 | **0.10 s** |
| `agentic` (routing) | 0.739 | 0.819 | 0.702 | 8.17 s |
| `dense_rerank` | 0.721 | 0.798 | 0.679 | 4.50 s |
| `hybrid_rerank` | 0.716 | 0.804 | 0.685 | 5.05 s |
| `hybrid` | 0.493 | 0.654 | 0.436 | 0.12 s |

Plain dense search is both the most accurate and the fastest. The latencies above were
measured while the laptop was short of memory, so treat them as rough; the
[Scaling](#scaling) section has clean measurements.

**What this means:** the simplest setup wins. Adding a reranker, routing or keyword search
lowered recall@5 and (except plain `hybrid`) made responses much slower.

### Answer quality (first 40 questions, dense + rerank)

Faithfulness is the share of the answer's claims that the retrieved text supports. Answer
correctness is how closely the answer matches a reference answer. Context precision is how much
of the retrieved text was actually useful. All three are scored by an LLM judge (Ragas).

| Metric | Before the fixes | After | Gate |
|---|---|---|---|
| Faithfulness | 0.49 | **0.84** | 0.70 pass |
| Answer correctness | 0.22 | **0.45** | 0.55 **fail** |
| Context precision | 0.55 | **0.74** | 0.50 pass |

**What this means:** answers now stay close to the sources and the retrieved text is mostly
useful, but the answers still match the reference answers less often than the gate requires.

Read this with care. "Before" used the original answer key and reference answers; "after" uses
reference answers written from the verified sections, so the two are not a perfectly
like-for-like comparison. It is also a sample (the first 40 verified questions, none of them
unanswerable, so refusal accuracy was not measured), and the answers are judged by the same
kind of model that wrote them.

### Query routing

| Check | Result |
|---|---|
| Route accuracy on 17 probe questions | 17/17 (rules only, no LLM: 6/17) |
| Answerable golden questions wrongly refused | 0/114 |
| Law filter contains the correct law | 66/66 |

**What this means:** the router sorts the probe questions correctly and does not wrongly refuse real ones.
The probes are small and hand-written, so this shows the router works, not how well it generalises.

The probes are hand-written for this project and the router prompt was tuned on five questions
it first got wrong, so expect lower numbers on unseen questions. Routing did not improve
recall (0.739 against 0.763 for plain dense search) and adds about 1 s; it is useful for
refusing off-topic questions and looking up named sections, not for accuracy.

[↑ Back to top](#contents)

## Problems and how each was solved

Each problem below was found by measuring, not guessing. Every experiment is logged in
`reports/benchmarks/experiments.json` and can be re-run with `scripts/retrieval_diagnostics.py`.
Each one follows the same pattern: **Symptom**, **How we found it**, **Fix**, **Result**, and a caveat where there is one.

### 1. The test itself was wrong

**Symptom:** recall@5 was 0.17 even though the right *law* was in the top 5 for 97% of questions.

**How we found it:** we measured how far down the results the answer sits. Even the top 100
results held the right section only 44% of the time, which is too low for a ranking problem.
So we checked the golden set: an LLM read only each gold section's text (never retrieval
results) and said whether it contained the answer. **Only 18 of 114 did.** For example, the
Labour Act question "maximum working hours" pointed at the probation section, and the
National Assembly question pointed at the House of Representatives article.

**Fix:** rebuild the answer key from the law text itself (`scripts/relabel_golden.py`). An LLM
picks candidate sections from the law's table of contents, a second pass verifies each against
the full section text, and the retriever is never consulted. 95 questions were verified, 19
could not be (and are excluded), 18 are unanswerable. The original file is kept as
`golden.jsonl`; the new one is `golden_v2.jsonl`.

**Result:** the same index went from recall@5 0.167 to **0.584**.

![Same index, two answer keys](reports/benchmarks/fig1_answer_key.png)

**Caveat:** the new labels are LLM-built and I spot-checked only a few. Have a Nepali legal
reader review them before relying on them.

### 2. The text read from the PDFs was corrupted

**Symptom:** chunks contained text like `सूचनाको िकः` instead of `सूचनाको हकः`.

**How we found it:** we listed the fonts inside each PDF. They use legacy Nepali fonts
(Preeti, Himali), and the Civil Code came out as almost entirely Latin characters. The existing
OCR fallback only ran on near-empty pages, so it never triggered. We then compared the text layer
against Tesseract OCR on sample pages: OCR was correct on both.
(OCR, optical character recognition, reads the text from an image of the page.)

**Fix:** OCR every page (`scripts/ocr_pdfs.py`, ingest with `--ocr`). We tested four OCR
settings on 20 pages and picked Nepali-only with `--psm 6` (a Tesseract mode that treats each page as one block of text): it found 35 of 36 section headings,
against 23 for the default, and removed the English gibberish the default produced.

**Result:** on the original key, recall@5 rose from 0.044 to 0.167, and the Civil Code gained
its first section numbers.

### 3. Section headings were lost

**Symptom:** only 163 of the Constitution's 308 articles were found, and questions about
missing articles could not be answered.

**How we found it:** we listed which articles were missing and looked at the OCR text for them.
OCR reads the full stop after a number as a comma (`९, राष्ट्रिय गान`), sometimes drops the number,
and cross-reference lines like "धारा ७६ बमोजिम" were being mistaken for headings.

**Fix (chunker v2):** accept `.`, `,`, `।` and `:` after a number; require each heading number to
continue the sequence, so list items and cross-references are not mistaken for headings; and
infer a number that OCR dropped from a title ending in a colon.
(The chunker is the code that splits each law into section-sized pieces, called chunks, before they are indexed.)

**Result:** Constitution articles found rose from 163 to **302 of 308**, and recall@5 from
0.584 to **0.700**.

### 4. Chunks did not say where they came from

**Symptom:** a bare paragraph like "(२) कसैलाई पनि मृत्युदण्डको सजाय..." gives the embedding
model no clue which law it belongs to.

**Fix:** embed each chunk together with its law name (Nepali and English), part, chapter and
section number (`--context`). The text shown to users is unchanged.

**Result:** recall@5 rose from 0.700 to **0.763**.

![Recall at different depths](reports/benchmarks/fig3_recall_ceiling.png)

### 5. Keyword (hybrid) search made things worse

**Symptom:** hybrid scored below dense-only, which should not happen when keyword search is set
up well. (Dense search matches meaning using embeddings. Keyword search matches exact words.
Hybrid search combines the two.)

**How we found it:** we broke the result down by question language, counting how often a correct section
appears in the top 5. Dense search found one for 89% of English and 88% of Nepali questions, so
cross-language search already works. Hybrid fell to 43% for English questions, because an English
question shares almost no words with Nepali text, and it also lost on Nepali (79%). We then lowered the keyword weight to 0.5, 0.25 and 0.1:
recall improved each time but never passed dense-only.

**Fix:** dense search is now the default.

![Keyword weight sweep](reports/benchmarks/fig4_keyword_weight.png)

**Not tested:** the keyword side here is BGE-M3's learned sparse weights (BGE-M3 is the embedding model; its sparse output scores
words by learned importance), not classic BM25 (a standard word-frequency ranking formula) with a
Nepali tokenizer. A proper BM25 might behave differently.

### 6. The reranker costs time and did not help

**Symptom:** reranking raised p95 latency from about 0.1 s to about 4.5 s.

**How we found it:** the final comparison. dense + rerank scored 0.721 against 0.763 for dense
alone. The reranker does rescue weak candidates (hybrid went from 0.493 to 0.716), but only back
to roughly dense level.

**Fix:** reranking is off by default. Latency work continues in [Scaling](#scaling).

[↑ Back to top](#contents)

## Scaling

Three terms matter here. **Requests per second (RPS)** is how many questions the system can
handle at once. **Time to first token (TTFT)** is how long a user waits before the streamed
answer starts to appear. **p95** means 95% of requests are faster than that time, so it shows
the slow end that users actually notice.

This section is the running record of how the system is made fast enough, in the order it was done.

### Requirements

| Requirement | Target |
|---|---|
| Throughput | 22 requests/s average, 50 requests/s peak |
| Time to first token (TTFT), p95 | under 2–3 s: what the user feels |
| Retrieval, p95 | under 500 ms |
| Errors | under 1% |

A full LLM answer takes seconds to write, so the target is TTFT (when the streamed answer
starts), not the time for the whole answer.

### Latency budget (p95, per request)

| Stage | Budget | Measured |
|---|---|---|
| Embed the question + vector search | 130 ms | about 100 ms (dense) |
| Rerank top 30 | 150–300 ms | about 4,400 ms (noisy: laptop under memory pressure) |
| LLM time to first token | 800–1,500 ms | not measured yet |
| App overhead | 100 ms | not measured yet |

**What this means:** the reranker is the one stage far over its budget. Embedding and search already fit.
The last two stages are still unmeasured.

### Method

1. Define the requirements (above).
2. Measure the baseline: per-stage timings and a load test.
3. Find the one bottleneck limiting the system right now.
4. Fix only that.
5. Measure again against the baseline, and repeat until the requirements are met.

Laptop measurements are used to compare changes against each other. The final numbers against
the requirements need a server, because a laptop cannot sustain this load.

### Scaling log

Every step is recorded here, and raw numbers go to `reports/benchmarks/latency.json` and
`load_test.json`. Tools: `scripts/benchmark_latency.py` (per-stage timings, recall) and
`scripts/load_test.py` (throughput, TTFT, errors).

| # | Step | Finding or change | Result | Status |
|---|---|---|---|---|
| 1 | Choose the default retrieval method | Dense beat hybrid and every reranked config | recall@5 0.763 at about 0.1 s, against 0.72 at about 4.5 s with a reranker | Done |
| 2 | Baseline on the laptop | | | Next |
| 3 | Fix the largest bottleneck | | | |
| 4 | Make the Docker image lean | The image installs about 2.5 GB of unused GPU libraries | | Planned |
| 5 | Run several API workers | One process cannot reach the target | | Planned |
| 6 | Load test on a server | Compare against the requirements | | Planned |

**What this means:** only step 1 is finished. Steps 2 and 3 will be filled in as they are measured.

Latency changes already coded but not yet measured: loading the models when the server starts,
running the router's LLM call in parallel with the first search, and a shorter reranker input.

[↑ Back to top](#contents)

## Features

- Dense retrieval over OCR'd, section-aware chunks, with optional keyword search and reranking
- Query routing with `search_law` / `lookup_section` tools and a recorded tool-call trace
- Citation validation and refusal when context is insufficient
- Evaluation suite with a release gate and a verified answer key
- Langfuse tracing (a service that records each request's steps), `/metrics` (latency, cost, cache hits), response cache, daily budget limit
- React frontend with streamed answers and response timing

[↑ Back to top](#contents)

## Quickstart

Start the vector database, download the PDFs, build the images, OCR the PDFs, then chunk and index them.

```bash
cp .env.example .env                  # add NPL_RAG_LLM_API_KEY
uv sync                               # Python dependencies
docker compose up -d qdrant           # vector database
uv run python scripts/download_docs.py
docker compose up -d --build api frontend
docker compose exec api python scripts/ocr_pdfs.py                  # OCR the PDFs (needs Tesseract)
uv run python scripts/ingest.py --recreate --ocr --context          # chunk and index
```

Open http://localhost:5173. Without the warm-up, the first question is slow while the models load.

Frontend with hot reload (stop the Docker frontend first):

```bash
cd frontend && npm install && npm run dev
```

To use routing, start the API with `NPL_RAG_EXPERIMENT=agentic`.

[↑ Back to top](#contents)

## Corpus

7 Nepali-language PDFs from the Nepal Law Commission (the site hosts **no**
English editions — English questions are a cross-lingual feature, not a
translation gap):

| doc_id | Law | Pages |
|---|---|---|
| `constitution_2015_ne` | नेपालको संविधान २०७२ (Constitution of Nepal 2015) | 183 |
| `labour_act_2074_ne` | श्रम ऐन २०७४ (Labour Act 2074) | 92 |
| `consumer_protection_act_2075_ne` | उपभोक्ता संरक्षण ऐन २०७५ (Consumer Protection Act 2075) | 33 |
| `muluki_civil_code_2074_ne` | मुलुकी देवानी संहिता २०७४ (Muluki Civil Code) | 252 |
| `muluki_criminal_code_2074_ne` | मुलुकी अपराध संहिता २०७४ (Muluki Criminal Code) | 122 |
| `right_to_information_act_2064_ne` | सूचनाको हकसम्बन्धी ऐन २०६४ (RTI Act 2064) | 17 |
| `electronic_transactions_act_2063_ne` | विद्युतीय (इलेक्ट्रोनिक) कारोबार ऐन २०६३ (ETA 2063) | 34 |

Source PDFs: `data/raw/*.pdf` + `manifest.json` (source URL, fetch path, bytes).
**Procurement/tender/bidding laws are deliberately out of scope.**

### Fetching notes (API surprises)

<details>
<summary>Fetching notes (click to expand)</summary>

The Wayback Machine is the Internet Archive's copy of old web pages. It is used as a fallback when the official site fails.

- The Law Commission CDN (`giwmscdnone.gov.np`) drops TLS before sending
  headers for media files on some networks — `download_docs.py` falls back to
  the Wayback Machine (`0id_` rewrite), then to the CDX index largest-snapshot
  list.
- Wayback captures are sometimes truncated at exactly 1 MiB; every candidate is
  checked for a `%PDF-` magic + `%%EOF` tail before being accepted.
- Rate-limited: one request per `--delay` seconds, robots.txt checked first.

</details>

[↑ Back to top](#contents)

## Configuration

<details>
<summary>Configuration reference (click to expand)</summary>

Precedence (highest wins): environment (`NPL_RAG_*`) > experiment YAML > `configs/base.yaml`.

| Experiment | Retrieval | Rerank | Routing |
|---|---|---|---|
| `dense_only` (default) | dense | no | no |
| `dense_rerank` | dense | yes | no |
| `hybrid` | dense + keyword | no | no |
| `hybrid_rerank` | dense + keyword | yes | no |
| `agentic` | dense | yes | yes |

Set `serving.daily_budget_usd` in `configs/base.yaml` to cap daily LLM spend (0 = off).

</details>

[↑ Back to top](#contents)

## API

<details>
<summary>API reference (click to expand)</summary>

| Endpoint | Description |
|---|---|
| `GET /health` | Status and active experiment |
| `POST /ask` | `{question, language}` → answer, citations, usage, route, tool calls |
| `POST /ask/stream` | Same, as newline-delimited JSON: `token` events, then `done` or `error` |
| `GET /metrics` | Prometheus text (`?format=json` for JSON) |
| `POST /feedback` | Thumbs up/down on a traced answer |

Send `X-API-Key` when `NPL_RAG_API_KEY` is set. The frontend proxy adds it server-side,
so the key never reaches the browser.

</details>

[↑ Back to top](#contents)

## Evaluation

Answer keys: `data/eval/golden.jsonl` (original, 132 items, many labels wrong) and
`data/eval/golden_v2.jsonl` (rebuilt, 95 verified questions). Select one with
`NPL_RAG_GOLDEN=data/eval/golden_v2.jsonl`. Thresholds live in `configs/base.yaml`;
`run_eval.py` exits non-zero when a metric misses one.

```bash
export NPL_RAG_GOLDEN=data/eval/golden_v2.jsonl
uv run python scripts/run_eval.py --compare --retrieval-only          # all configs
uv run python scripts/run_eval.py --config configs/experiments/dense_rerank.yaml --subset 40
uv run python scripts/retrieval_diagnostics.py --tag E9 --desc "what changed"   # log an experiment
uv run python scripts/audit_labels.py                                 # check answer-key labels
uv run python scripts/run_routing_eval.py                             # router
```

[↑ Back to top](#contents)

## Development

<details>
<summary>Development commands and folder layout (click to expand)</summary>

Run the linter, type checker and tests:

```bash
make lint typecheck test        # 122 tests, ruff, mypy strict
```

Folder layout:

```
configs/              base.yaml + experiments/
frontend/             React + TypeScript UI, nginx proxy
scripts/              download, OCR, ingest, evaluation, diagnostics, benchmarks
src/nepal_law_rag/    api, ingestion, retrieval, routing, generation, evals, observability
data/                 PDFs, chunks, answer keys
reports/benchmarks/   experiment records and charts
```

</details>

[↑ Back to top](#contents)

## License

Private portfolio project; law texts are public domain sources from lawcommission.gov.np.

[↑ Back to top](#contents)

## Glossary

- **Answer correctness**: how closely a generated answer matches the reference answer.
- **Answer key**: see *golden set*.
- **BGE-M3**: the multilingual embedding model used here. It produces both dense vectors and sparse (word-weight) scores.
- **BGE-M3 sparse weights**: per-word importance scores the model learns; the keyword side of hybrid search uses these.
- **BM25**: a classic keyword ranking formula based on word frequency. Not used here (see problem 5).
- **Cache (response cache)**: stores earlier answers so a repeated question is answered instantly.
- **Chunk / chunker**: a chunk is one piece of law text (about a section) that is indexed; the chunker is the code that makes them.
- **Context headers**: the law name, part, chapter and section number added to a chunk before it is embedded.
- **Context precision**: how much of the retrieved text was actually useful for the answer.
- **Dense search**: search by meaning, using embeddings.
- **Embedding**: a list of numbers that represents the meaning of a text.
- **Faithfulness**: the share of an answer's claims that the retrieved text supports.
- **Golden set**: questions with known correct law sections, used to score the system.
- **Hybrid search**: dense search combined with keyword search.
- **Keyword search**: search by matching exact words.
- **Langfuse**: a service that records each request's steps for later inspection.
- **LLM**: large language model, the model that writes the answer.
- **MRR**: mean reciprocal rank; the average of 1 divided by the rank of the first correct result.
- **nDCG@10**: a score for how well the top 10 results are ordered.
- **OCR**: optical character recognition; reading text from an image of a page.
- **p50 / p95 latency**: the time that 50% / 95% of requests finish within.
- **Prometheus text**: a plain-text metrics format that monitoring tools can read; `/metrics` returns it.
- **`--psm 6`**: a Tesseract setting that treats each page as one uniform block of text.
- **Qdrant**: the vector database that stores the chunks and searches them.
- **Query routing**: deciding what kind of question this is (for example off-topic or a named section) before searching.
- **recall@k**: the share of questions whose correct section is among the top k results.
- **recall@100**: recall with the top 100 results; shows whether the right section can be retrieved at all.
- **Refusal accuracy**: how often the system correctly refuses questions the laws do not cover.
- **Release gate**: minimum scores the system must reach; `run_eval.py` exits non-zero when one is missed.
- **Reranker**: a second model that re-orders the top search results by reading each question and chunk together.
- **RPS**: requests per second.
- **Tesseract**: the open-source OCR program used here.
- **TTFT**: time to first token; how long until a streamed answer starts to appear.
- **Unanswerable / unverifiable questions**: unanswerable ones are not covered by the laws, so the right behaviour is to refuse; unverifiable ones could not be checked against a section and are excluded.
- **Wayback Machine fallback**: when the official site fails, `download_docs.py` fetches the PDF from the Internet Archive's copy.

[↑ Back to top](#contents)

## Questions for the author

These are things I could not resolve from the README alone. I left the text as written.

1. **114 vs 132 vs 95.** The original answer key is described as 132 items, problem 1 and the routing table use 114, and the rebuilt key has 95 verified questions (plus 19 unverifiable and 18 unanswerable). Is 114 the 95 + 19 answerable questions? It is never stated.
2. **Where does 0.55 come from?** The recall target and the answer-correctness gate are both 0.55. The README does not say how the thresholds were chosen. The other gates are 0.70 (faithfulness) and 0.50 (context precision).
3. **"97% of questions" in problem 1.** The right law is said to be in the top 5 for 97% of questions. That law-level figure is not shown in any table. Which report holds it?
4. **Blank recall@100 for the Start row** in the retrieval table. Was it not measured?
5. **Latency of the reranker.** It appears as "about 4.5 s" (problem 6, scaling log) and "about 4,400 ms" (latency budget table), and the 4.50 s p95 in the final comparison. Are these the same measurement?
6. **Source of the "Before the fixes" answer scores** (0.49, 0.22, 0.55). Which report or file holds them?
7. **"66/66" in the routing table.** What is the denominator (which 66 questions)?
8. **Warm-up.** The Quickstart says "Without the warm-up, the first question is slow", but warm-up is described only as coded and not yet measured in Scaling. Is it on by default, and how is it switched off?
9. **Problems 4, 5 and 6 are missing parts of the pattern.** Problem 4 has no "How we found it", and problems 5 and 6 have no separate "Result". How was problem 4 found, and should 5 and 6 state their result explicitly?
10. **Wayback fetching details.** "`0id_` rewrite" and "the CDX index largest-snapshot list" are not explained. What do they do?
11. **Configuration table.** The `agentic` row says rerank is on, while the default `rerank_enabled` is now off. Is rerank set on in `agentic.yaml`?
12. **License.** The line says "Private portfolio project", while the repository is on GitHub and the laws are described as public domain. Should it state a formal license for the code?
13. **Scaling log steps 2 and 3** have empty Result cells. They are waiting on the latency benchmarks that are still running.

[↑ Back to top](#contents)
