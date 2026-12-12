# Eval comparison

| Config | recall@5 | recall@10 | MRR | nDCG@10 | faithfulness | correctness | context prec. | refusal acc. | p95 (s) | $/1k | gate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| agentic (retrieval-only) | 0.739 | 0.819 | 0.702 | 0.690 | n/a | n/a | n/a | n/a | 8.17 | 0.0000 | PASS |
| dense_only (retrieval-only) | 0.763 | 0.848 | 0.714 | 0.704 | n/a | n/a | n/a | n/a | 0.10 | 0.0000 | PASS |
| dense_rerank (retrieval-only) | 0.721 | 0.798 | 0.679 | 0.668 | n/a | n/a | n/a | n/a | 4.50 | 0.0000 | PASS |
| hybrid (retrieval-only) | 0.493 | 0.654 | 0.436 | 0.458 | n/a | n/a | n/a | n/a | 0.12 | 0.0000 | FAIL |
| hybrid_rerank (retrieval-only) | 0.716 | 0.804 | 0.685 | 0.671 | n/a | n/a | n/a | n/a | 5.05 | 0.0000 | PASS |
