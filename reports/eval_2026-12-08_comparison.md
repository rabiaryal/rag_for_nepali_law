# Eval comparison

| Config | recall@5 | recall@10 | MRR | nDCG@10 | faithfulness | correctness | context prec. | refusal acc. | p95 (s) | $/1k | gate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dense_only (fake-llm) | 0.731 | 0.792 | 0.712 | 2.419 | n/a | n/a | n/a | 0.000 | 0.00 | 0.0450 | FAIL |
| hybrid (fake-llm) | 0.652 | 0.697 | 0.576 | 2.148 | n/a | n/a | n/a | 0.000 | 0.00 | 0.0450 | FAIL |
| hybrid_rerank (fake-llm) | 0.803 | 0.803 | 0.757 | 1.686 | n/a | n/a | n/a | 0.000 | 0.00 | 0.0450 | FAIL |
