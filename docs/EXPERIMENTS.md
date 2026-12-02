# Experiments

Every number here is produced by `researchiq eval` (see [`src/researchiq/evaluation/experiments.py`](../src/researchiq/evaluation/experiments.py)); raw output is in [`results/experiments.json`](results/experiments.json). Nothing was edited by hand.

## Read this first: what these results are and are not

- **Offline configuration.** They were produced in a sandbox with no access to Hugging Face, so the embedding model was the **LSA embedder** (TF-IDF + SVD fitted on the library) or the **hashing embedder**, and the reranker was the **lexical reranker**, not BGE. The answerer was the **extractive** one, not an LLM. The pipeline code is identical; only the models differ. `researchiq eval --embedding bge --reranker bge --out docs/results/bge` (needs `pip install -e ".[models]"`) produces the real-model numbers, and adds a BGE row to R1.
- **Tiny, synthetic benchmark.** Five **fictional** papers (40 chunks) written for this repo, and 30 hand-written questions (27 answerable, 3 not). The answerable set is 23 factual or comparison questions and only 4 follow-ups. With n this small, 95% bootstrap intervals are wide, and most differences below are inside them. This is a fixture for catching regressions and showing trade-offs, not evidence of performance on real papers.
- **Parsing was tested on generated single-column PDFs only.** Real two-column arXiv PDFs, equations and tables are not covered by these numbers.
- **Relevance labels** are evidence sentences: a chunk is relevant if it contains one verbatim.
- **RAGAS** needs a judge LLM and was not run. This repo's `researchiq eval` does not call it; the faithfulness numbers here come from the built-in lexical checker.
- **Tokens** are estimated at about 4 characters per token. Latency is single-process wall time with everything local, so absolute milliseconds say little about a real deployment.

## Findings

1. **Embedding models (R1).** LSA beats the hashing embedder on MRR (0.774 vs 0.693), but the intervals overlap. Both are weak stand-ins; BGE is not measured.
2. **Retrieval configuration (R2).** Semantic, BM25 and hybrid are indistinguishable here (MRR 0.774, 0.792, 0.782). The offline lexical reranker made things **worse** (MRR 0.710). This benchmark cannot show the benefit of hybrid search, and says nothing about the BGE cross-encoder.
3. **Chunk size (R3).** 300-character chunks are worse (Recall@5 0.848 vs 0.891). 700 and 1,200 characters are identical because every section is shorter than 700 characters, so the splitter never cuts them. A test on longer papers is needed to compare larger sizes.
4. **Scoping to named papers (R4).** No measurable effect (MRR 0.782 vs 0.783): questions that name a paper already contain its distinctive words. Its value is in questions with generic wording.
5. **Conversation memory (R5).** The only clear effect: on the 4 follow-up questions, MRR rises from 0.196 to 0.625 and Recall@1 from 0.0 to 0.5 when follow-ups are expanded with the previous question and scoped to the papers cited before. n = 4, so treat this as a demonstration that the mechanism works, not an estimate of its size.
6. **Hallucination detection (R6).** The lexical checker flagged 0 of 17 faithful claims and caught all 15 claims with one changed number and all 17 claims taken from a different paper. These corruptions are easy by construction (a changed digit, or sentences whose words are absent from the context). Real hallucinations are paraphrased and subtle, so this is a sanity check of the mechanism, not a measure of real-world recall. The optional LLM judge is there for those cases and was not measured.
7. **End to end (R7).** With the extractive answerer, 83% of evidence reached the context, faithfulness is 0.963 (one answer wrongly abstained and scores 0) and none of the 3 unanswerable questions were refused. The off-topic guard only fires when almost no query word matches, so it does not catch unanswerable questions.

---

### Environment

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

### R1. Embedding model (semantic search only)

| Configuration | n | R@1 | R@3 | R@5 | R@10 | MRR | NDCG@10 | p50 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hashing (vector only) | 23 | 0.543 | 0.739 | 0.826 | 0.870 | 0.693 | 0.725 | 3.4 |
| lsa (vector only) | 23 | 0.652 | 0.761 | 0.891 | 0.935 | 0.774 | 0.807 | 4.2 |

| Configuration | Recall@5 (95% CI) | MRR (95% CI) |
| --- | ---: | ---: |
| hashing (vector only) | 0.826 (0.67-0.96) | 0.693 (0.53-0.84) |
| lsa (vector only) | 0.891 (0.76-1.00) | 0.774 (0.62-0.91) |

### R2. Retrieval configuration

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

### R3. Chunk size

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

### R4. Scoping to named papers

| Configuration | n | R@1 | R@3 | R@5 | R@10 | MRR | NDCG@10 | p50 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No scoping | 23 | 0.652 | 0.804 | 0.891 | 0.957 | 0.782 | 0.817 | 4.7 |
| Scope to named papers | 23 | 0.652 | 0.804 | 0.891 | 0.957 | 0.783 | 0.819 | 3.5 |

| Configuration | Recall@5 (95% CI) | MRR (95% CI) |
| --- | ---: | ---: |
| No scoping | 0.891 (0.76-1.00) | 0.782 (0.63-0.91) |
| Scope to named papers | 0.891 (0.76-1.00) | 0.783 (0.64-0.91) |

### R5. Conversation memory

| Configuration | n | R@1 | R@3 | R@5 | R@10 | MRR | NDCG@10 | p50 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No memory | 4 | 0.000 | 0.250 | 0.750 | 0.750 | 0.196 | 0.329 | 4.0 |
| With memory | 4 | 0.500 | 0.750 | 0.750 | 0.750 | 0.625 | 0.658 | 3.6 |

| Configuration | Recall@5 (95% CI) | MRR (95% CI) |
| --- | ---: | ---: |
| No memory | 0.750 (0.25-1.00) | 0.196 (0.06-0.30) |
| With memory | 0.750 (0.25-1.00) | 0.625 (0.25-1.00) |

### R6. Hallucination detection

| Measure | Rate (95% CI) | n |
| --- | ---: | ---: |
| Faithful claims wrongly flagged | 0.000 (0.00-0.00) | 17 |
| Claims with a changed number detected | 1.000 (1.00-1.00) | 15 |
| Claims from another paper detected | 1.000 (1.00-1.00) | 17 |

### R7. End to end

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
