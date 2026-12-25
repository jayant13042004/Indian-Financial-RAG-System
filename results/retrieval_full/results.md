| Config | Recall@5 | MRR | Faithfulness | Correctness | Refusal acc. | False refusal | Ret p50 ms | Ret p95 ms | p50 ms | p95 ms | $/query | Judge failures | Gen failures |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 baseline (fixed + dense) | 80.2% | 0.648 | - | - | - | - | 36 | 67 | - | - | - | - | - |
| 1 + section chunking | 85.2% | 0.727 | - | - | - | - | 37 | 45 | - | - | - | - | - |
| 2 + hybrid (BM25+RRF) | 100.0% | 0.853 | - | - | - | - | 58 | 82 | - | - | - | - | - |
| 3 + reranker | 96.3% | 0.807 | - | - | - | - | 784 | 1004 | - | - | - | - | - |
