# nepal-law-rag

Bilingual (Nepali/English) question answering over Nepal's public laws, with citations.

## The problem

Nepal's laws are published as long Nepali-language PDFs: 733 pages across the seven
documents used here, with no official English editions on the source site. Finding the
section that answers a question means knowing which law to open and reading Nepali legal text.

This project lets you ask in Nepali or English and get an answer that cites
`Law § Section`, or a refusal when the indexed laws don't cover the question. Because a
confident wrong answer about the law is harmful, it is built **evaluation-first**: a
golden question set, automated metrics and a release gate decide whether it is good enough.

**Current status: retrieval is below the release target**, mainly because Nepali text is
corrupted in the PDF text layer. OCR fixes much of this (see [problem faced](#problem-faced)).

## Results

Measured on 2026-12-10/11 on a 16 GB Apple Silicon laptop with `gpt-4o-mini`. The index has
1,121 chunks before OCR and 1,589 after.

### Retrieval before and after OCR (114 answerable questions, recall@5)

![Retrieval recall@5 before and after OCR](reports/benchmarks/recall_comparison.png)

| Config | recall@5 before | recall@5 after | MRR before | MRR after | p95 latency |
|---|---|---|---|---|---|
| `dense_only` | 0.044 | **0.167** | 0.024 | 0.117 | 0.10 s |
| `hybrid` | 0.035 | **0.132** | 0.023 | 0.077 | 0.17 s |
| `hybrid_rerank` | 0.061 | **0.180** | 0.047 | 0.133 | 6.35 s |
| `agentic` (routing) | 0.083 | **0.175** | 0.077 | 0.147 | 10.51 s |

OCR improved recall@5 by two to four times. It is still below the release target of 0.55.

### Answer quality before OCR (`hybrid_rerank`, first 40 questions only)

| Metric | Overall | English | Nepali | Gate threshold |
|---|---|---|---|---|
| Faithfulness | 0.491 | 0.429 | 0.522 | 0.70 |
| Answer correctness | 0.217 | 0.336 | 0.101 | 0.55 |
| Context precision | 0.546 | | | 0.50 |

p50 latency 6.9 s, p95 11.1 s, cost **$0.41 per 1,000 questions**.

This is a sample, not the full set: it is the *first* 40 questions (not random) and contains
no unanswerable ones, so refusal accuracy was not measured. Scores are judged by the same
model that writes the answers.

### Query routing

| Check | Result |
|---|---|
| Route accuracy on 17 probe questions | 17/17 (rules only, no LLM: 6/17) |
| Answerable golden questions wrongly refused | 0/114 |
| Law filter contains the correct law | 66/66 |

The probes are hand-written for this project and the router prompt was tuned against five
golden questions it first got wrong, so expect lower numbers on unseen questions.

## problem faced

### 1. Ingestion trusts the PDF text layer

The PDFs use legacy Nepali fonts, so the text stored inside them is wrong (`हकः` becomes
`िकः`) and search runs on damaged text.

**Solution:** ignore the text layer and OCR every page with Tesseract (Nepali).

**Implemented:** Yes. recall@5 improved two to four times.

### 2. Chunking depends on detecting section headings

When detection fails, sections are lost silently. Before OCR the whole Civil Code had none.

**Solution:** validate each document after chunking and stop ingestion if sections are missing.

**Implemented:** Partly. OCR recovered the Civil Code (642 sections), and golden sections
missing from the index fell from 29 to 8. There is no validation step yet.

### 3. A router that can refuse may reject real questions

The router refused 5 of 114 answerable questions before even searching.

**Solution:** search when unsure, and let the answer step refuse if the evidence is weak.

**Implemented:** Yes. Wrong refusals dropped to 0 of 114.

### 4. Reranking trades speed for ranking quality

Reranking raises p95 retrieval latency from 0.17 s to 6.35 s.

**Solution:** rerank fewer candidates, or run the reranker on a GPU.

**Implemented:** No.

## Features

- Hybrid retrieval (BGE-M3 dense + sparse, reciprocal rank fusion) with cross-encoder reranking
- Query routing with `search_law` / `lookup_section` tools and a recorded tool-call trace
- Citation validation and refusal when context is insufficient
- Evaluation suite with a release gate
- Langfuse tracing, `/metrics` (latency, cost, cache hits), response cache, daily budget limit
- React frontend with streamed answers and response timing

## Quickstart

```bash
cp .env.example .env                  # add NPL_RAG_LLM_API_KEY
uv sync                               # Python dependencies
docker compose up -d qdrant           # vector database
uv run python scripts/download_docs.py
docker compose up -d --build api frontend
docker compose exec api python scripts/ocr_pdfs.py     # OCR the PDFs (needs Tesseract)
uv run python scripts/ingest.py --recreate --ocr       # chunk and index
```

Open http://localhost:5173. The first question is slow while the models load.

Frontend with hot reload (stop the Docker frontend first):

```bash
cd frontend && npm install && npm run dev
```

To use routing, start the API with `NPL_RAG_EXPERIMENT=agentic`.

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

- The Law Commission CDN (`giwmscdnone.gov.np`) drops TLS before sending
  headers for media files on some networks — `download_docs.py` falls back to
  the Wayback Machine (`0id_` rewrite), then to the CDX index largest-snapshot
  list.
- Wayback captures are sometimes truncated at exactly 1 MiB; every candidate is
  checked for a `%PDF-` magic + `%%EOF` tail before being accepted.
- Rate-limited: one request per `--delay` seconds, robots.txt checked first.

## Configuration

Precedence (highest wins): environment (`NPL_RAG_*`) > experiment YAML > `configs/base.yaml`.

| Experiment | Retrieval | Routing |
|---|---|---|
| `dense_only` | dense | no |
| `hybrid` | dense + sparse | no |
| `hybrid_rerank` | hybrid + rerank | no |
| `agentic` | hybrid + rerank | yes |

Set `serving.daily_budget_usd` in `configs/base.yaml` to cap daily LLM spend (0 = off).

## API

| Endpoint | Description |
|---|---|
| `GET /health` | Status and active experiment |
| `POST /ask` | `{question, language}` → answer, citations, usage, route, tool calls |
| `POST /ask/stream` | Same, as newline-delimited JSON: `token` events, then `done` or `error` |
| `GET /metrics` | Prometheus text (`?format=json` for JSON) |
| `POST /feedback` | Thumbs up/down on a traced answer |

Send `X-API-Key` when `NPL_RAG_API_KEY` is set. The frontend proxy adds it server-side,
so the key never reaches the browser.

## Evaluation

Golden set: `data/eval/golden.jsonl`, 132 items in Nepali and English, 18 of them
unanswerable (process in `data/eval/README.md`). Thresholds live in `configs/base.yaml`;
`run_eval.py` exits non-zero when a metric misses one.

```bash
uv run python scripts/run_eval.py --compare --retrieval-only     # retrieval, all configs
uv run python scripts/run_eval.py --config configs/experiments/hybrid_rerank.yaml --subset 40
uv run python scripts/run_routing_eval.py                        # router
```

A full `--compare` with answer scoring takes several hours on a 16 GB laptop.

## Development

```bash
make lint typecheck test        # 120 tests, ruff, mypy strict
```

```
configs/              base.yaml + experiments/
frontend/             React + TypeScript UI, nginx proxy
scripts/              download, ingest, evaluation
src/nepal_law_rag/    api, ingestion, retrieval, routing, generation, evals, observability
data/                 PDFs, chunks, golden set
reports/              evaluation reports
```

## License

Private portfolio project; law texts are public domain sources from lawcommission.gov.np.
