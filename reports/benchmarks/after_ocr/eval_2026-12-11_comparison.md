# Eval comparison

| Config | recall@5 | recall@10 | MRR | nDCG@10 | faithfulness | correctness | context prec. | refusal acc. | p95 (s) | $/1k | gate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| agentic (retrieval-only) | 0.175 | 0.241 | 0.147 | 0.163 | n/a | n/a | n/a | n/a | 10.51 | 0.0000 | FAIL |
| dense_only (retrieval-only) | 0.167 | 0.197 | 0.117 | 0.135 | n/a | n/a | n/a | n/a | 0.10 | 0.0000 | FAIL |
| hybrid (retrieval-only) | 0.132 | 0.202 | 0.077 | 0.105 | n/a | n/a | n/a | n/a | 0.17 | 0.0000 | FAIL |
| hybrid_rerank (retrieval-only) | 0.180 | 0.224 | 0.133 | 0.155 | n/a | n/a | n/a | n/a | 6.35 | 0.0000 | FAIL |
