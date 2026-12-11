# Eval comparison

| Config | recall@5 | recall@10 | MRR | nDCG@10 | faithfulness | correctness | context prec. | refusal acc. | p95 (s) | $/1k | gate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| agentic (retrieval-only) | 0.083 | 0.123 | 0.077 | 0.084 | n/a | n/a | n/a | n/a | 10.35 | 0.0000 | FAIL |
| dense_only (retrieval-only) | 0.044 | 0.079 | 0.024 | 0.036 | n/a | n/a | n/a | n/a | 0.10 | 0.0000 | FAIL |
| hybrid (retrieval-only) | 0.035 | 0.048 | 0.023 | 0.029 | n/a | n/a | n/a | n/a | 0.18 | 0.0000 | FAIL |
| hybrid_rerank (retrieval-only) | 0.061 | 0.096 | 0.047 | 0.057 | n/a | n/a | n/a | n/a | 6.43 | 0.0000 | FAIL |
