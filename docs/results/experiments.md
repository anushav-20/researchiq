## Environment

| Setting | Value |
| --- | ---: |
| researchiq_version | `1.0.0` |
| python | `3.13.18` |
| embedder | `lsa` |
| reranker | `lexical` |
| answerer | `extractive (no LLM)` |
| papers | `5` |
| chunks | `40` |
| questions | `30` |
| answerable | `27` |
| unanswerable | `3` |

## R1. Embedding model (semantic search only)

| Configuration | n | R@1 | R@3 | R@5 | R@10 | MRR | NDCG@10 | p50 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hashing (vector only) | 23 | 0.543 | 0.739 | 0.826 | 0.870 | 0.693 | 0.725 | 3.4 |
| lsa (vector only) | 23 | 0.652 | 0.761 | 0.891 | 0.935 | 0.774 | 0.807 | 4.2 |

| Configuration | Recall@5 (95% CI) | MRR (95% CI) |
| --- | ---: | ---: |
| hashing (vector only) | 0.826 (0.67-0.96) | 0.693 (0.53-0.84) |
| lsa (vector only) | 0.891 (0.76-1.00) | 0.774 (0.62-0.91) |

## R2. Retrieval configuration

| Configuration | n | R@1 | R@3 | R@5 | R@10 | MRR | NDCG@10 | p50 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Semantic only | 23 | 0.652 | 0.761 | 0.891 | 0.935 | 0.774 | 0.807 | 4.1 |
| BM25 only | 23 | 0.652 | 0.804 | 0.891 | 0.957 | 0.792 | 0.825 | 0.0 |
| Hybrid (RRF) | 23 | 0.652 | 0.804 | 0.891 | 0.957 | 0.782 | 0.817 | 3.7 |
| Hybrid + reranker | 23 | 0.565 | 0.739 | 0.891 | 0.935 | 0.710 | 0.762 | 5.6 |

| Configuration | Recall@5 (95% CI) | MRR (95% CI) |
| --- | ---: | ---: |
| Semantic only | 0.891 (0.76-1.00) | 0.774 (0.62-0.91) |
| BM25 only | 0.891 (0.76-1.00) | 0.792 (0.65-0.92) |
| Hybrid (RRF) | 0.891 (0.76-1.00) | 0.782 (0.63-0.91) |
| Hybrid + reranker | 0.891 (0.76-1.00) | 0.710 (0.55-0.85) |

## R3. Chunk size

| Configuration | n | R@1 | R@3 | R@5 | R@10 | MRR | NDCG@10 | p50 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 300 characters | 23 | 0.609 | 0.761 | 0.848 | 0.891 | 0.737 | 0.769 | 4.0 |
| 700 characters | 23 | 0.652 | 0.804 | 0.891 | 0.957 | 0.782 | 0.817 | 4.4 |
| 1200 characters | 23 | 0.652 | 0.804 | 0.891 | 0.957 | 0.782 | 0.817 | 4.4 |

| Configuration | Recall@5 (95% CI) | MRR (95% CI) |
| --- | ---: | ---: |
| 300 characters | 0.848 (0.70-0.96) | 0.737 (0.58-0.88) |
| 700 characters | 0.891 (0.76-1.00) | 0.782 (0.63-0.91) |
| 1200 characters | 0.891 (0.76-1.00) | 0.782 (0.63-0.91) |


| Chunk size | Chunks | Mean chars |
| --- | ---: | ---: |
| 300 characters | 50 | 187 |
| 700 characters | 40 | 224 |
| 1200 characters | 40 | 224 |

## R4. Scoping to named papers

| Configuration | n | R@1 | R@3 | R@5 | R@10 | MRR | NDCG@10 | p50 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No scoping | 23 | 0.652 | 0.804 | 0.891 | 0.957 | 0.782 | 0.817 | 4.7 |
| Scope to named papers | 23 | 0.652 | 0.804 | 0.891 | 0.957 | 0.783 | 0.819 | 3.5 |

| Configuration | Recall@5 (95% CI) | MRR (95% CI) |
| --- | ---: | ---: |
| No scoping | 0.891 (0.76-1.00) | 0.782 (0.63-0.91) |
| Scope to named papers | 0.891 (0.76-1.00) | 0.783 (0.64-0.91) |

## R5. Conversation memory

| Configuration | n | R@1 | R@3 | R@5 | R@10 | MRR | NDCG@10 | p50 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No memory | 4 | 0.000 | 0.250 | 0.750 | 0.750 | 0.196 | 0.329 | 4.0 |
| With memory | 4 | 0.500 | 0.750 | 0.750 | 0.750 | 0.625 | 0.658 | 3.6 |

| Configuration | Recall@5 (95% CI) | MRR (95% CI) |
| --- | ---: | ---: |
| No memory | 0.750 (0.25-1.00) | 0.196 (0.06-0.30) |
| With memory | 0.750 (0.25-1.00) | 0.625 (0.25-1.00) |

## R6. Hallucination detection

| Measure | Rate (95% CI) | n |
| --- | ---: | ---: |
| Faithful claims wrongly flagged | 0.000 (0.00-0.00) | 17 |
| Claims with a changed number detected | 1.000 (1.00-1.00) | 15 |
| Claims from another paper detected | 1.000 (1.00-1.00) | 17 |

## R7. End to end

| Measure | Value |
| --- | ---: |
| evidence_in_context | 0.833 |
| answer_f1 | 0.249 |
| faithfulness | 0.963 |
| false_abstain | 0.037 |
| context_tokens | 296.481 |
| abstain_on_unanswerable | 0.000 |
| latency p50 ms | 7.8 |
| latency p95 ms | 11.6 |
