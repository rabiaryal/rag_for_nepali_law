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
corrupted during PDF extraction (see [System design challenges](#system-design-challenges)).

## Results

Measured on 2026-12-10/11 on a 16 GB Apple Silicon laptop, 1,121 indexed chunks, `gpt-4o-mini`.

### Retrieval (114 answerable questions, section-level matching)

| Config | recall@5 | recall@10 | MRR | nDCG@10 | p95 latency |
|---|---|---|---|---|---|
| `dense_only` | 0.044 | 0.079 | 0.024 | 0.036 | 0.10 s |
| `hybrid` | 0.035 | 0.048 | 0.023 | 0.029 | 0.18 s |
| `hybrid_rerank` | 0.061 | 0.096 | 0.047 | 0.057 | 6.43 s |
| `agentic` (routing) | **0.083** | **0.123** | **0.077** | **0.084** | 10.35 s |
| *Gate threshold* | *0.55* | | *0.45* | *0.45* | *30 s* |

The release target is recall@5 ≥ 0.55; no config reaches it yet. All scores are very low, so differences between configs are not strong evidence either way.

### Answer quality (`hybrid_rerank`, first 40 questions only)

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

## System design challenges

| Challenge | Why it matters | Solution | Status |
|---|---|---|---|
| **Ingestion trusts the PDF text layer** | Nepali text is extracted corrupted (`हकः` becomes `िकः`), so search runs on damaged text. This is the main reason retrieval scores are low | Check text quality at ingestion and route bad pages to Nepali OCR | Planned |
| **Chunking depends on detecting section headings** | When detection fails, sections are lost silently: the whole Civil Code has none, so it cannot be cited by section | Validate each document after chunking and stop ingestion if sections are missing | Planned |
| **A router that can refuse may reject real questions** | It refused 5 of 114 answerable questions before searching | Search when unsure, and let the answer step refuse if the evidence is weak. Now 0 of 114 | Solved |
| **Reranking trades speed for ranking quality** | p95 retrieval latency goes from 0.18 s to 6.43 s | Rerank fewer candidates, or run the reranker on a GPU | Planned |

## Features

- Hybrid retrieval (BGE-M3 dense + sparse, reciprocal rank fusion) with cross-encoder reranking
- Query routing with `search_law` / `lookup_section` tools and a recorded tool-call trace
- Citation validation and refusal when context is insufficient
- Evaluation suite with a release gate, run in CI
- Langfuse tracing, `/metrics` (latency, cost, cache hits), response cache, daily budget limit
- React frontend with streamed answers and response timing

## Architecture

```mermaid
flowchart LR
    PDF[Law PDFs] --> P[parse + chunk] --> Q[(Qdrant)]
    UI[React UI] -->|/api proxy| API[FastAPI]
    API --> R{router}
    R -->|greeting / off-topic| REF[refuse]
    R -->|search_law / lookup_section| Q
    Q --> RR[rerank] --> LLM[LLM] -->|streamed answer + citations| UI
    API --> OBS[Langfuse + /metrics]
```

The router runs only with the `agentic` config; the others go straight to search.

## Quickstart

```bash
cp .env.example .env                  # add NPL_RAG_LLM_API_KEY
uv sync                               # Python dependencies
docker compose up -d qdrant           # vector database
make ingest                           # download, parse and index the laws
docker compose up -d --build api frontend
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
