# Eval report — dense_rerank

- Generated: 2026-12-12
- Questions: 40
- Gate: **FAIL**

## Retrieval metrics

| Metric | Value |
|---|---|
| recall@5 | 0.667 |
| recall@10 | 0.792 |
| MRR | 0.660 |
| nDCG@10 | 0.665 |

## Answer metrics

| Metric | Value |
|---|---|
| faithfulness | 0.841 |
| answer correctness | 0.453 |
| context precision | 0.744 |
| refusal accuracy | n/a (0 unanswerable) |

## Performance

| Metric | Value |
|---|---|
| p50 latency | 5.59 s |
| p95 latency | 7.29 s |
| cost / 1,000 queries | $0.3165 |

## Retrieval by language

| Language | recall@5 | MRR | nDCG@10 | n |
|---|---|---|---|---|
| en | 0.627 | 0.656 | 0.660 | 21 |
| ne | 0.711 | 0.664 | 0.671 | 19 |

## Answers by language

| Language | faithfulness | correctness | refusal acc. | n |
|---|---|---|---|---|
| en | 0.737 | 0.311 | n/a | 21 |
| ne | 0.846 | 0.601 | n/a | 19 |

## Gate failures

- answer_correctness=0.453 < threshold 0.550
