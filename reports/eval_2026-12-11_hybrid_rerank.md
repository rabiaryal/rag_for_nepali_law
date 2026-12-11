# Eval report — hybrid_rerank

- Generated: 2026-12-11
- Questions: 40
- Gate: **FAIL**

## Retrieval metrics

| Metric | Value |
|---|---|
| recall@5 | 0.100 |
| recall@10 | 0.125 |
| MRR | 0.070 |
| nDCG@10 | 0.083 |

## Answer metrics

| Metric | Value |
|---|---|
| faithfulness | 0.491 |
| answer correctness | 0.217 |
| context precision | 0.546 |
| refusal accuracy | n/a (0 unanswerable) |

## Performance

| Metric | Value |
|---|---|
| p50 latency | 6.92 s |
| p95 latency | 11.09 s |
| cost / 1,000 queries | $0.4138 |

## Retrieval by language

| Language | recall@5 | MRR | nDCG@10 | n |
|---|---|---|---|---|
| en | 0.100 | 0.100 | 0.100 | 20 |
| ne | 0.100 | 0.040 | 0.067 | 20 |

## Answers by language

| Language | faithfulness | correctness | refusal acc. | n |
|---|---|---|---|---|
| en | 0.429 | 0.336 | n/a | 20 |
| ne | 0.522 | 0.101 | n/a | 20 |

## Gate failures

- recall_at_5=0.100 < threshold 0.550
- mrr=0.070 < threshold 0.450
- ndcg_at_10=0.083 < threshold 0.450
- faithfulness=0.491 < threshold 0.700
- answer_correctness=0.217 < threshold 0.550
