# Architecture Decision Records

Short records of the significant technical choices. New decisions are appended; old ones are superseded, not rewritten.

---

## ADR-001: Offline fallbacks for every model

**Context.** BGE and LLMs need network access and keys; a sandbox, a CI job or a reviewer may have neither.

**Decision.** Each model-backed stage has a dependency-free fallback behind the same interface: LSA embeddings, a lexical reranker and an extractive answerer. `auto` uses the real model if it loads and logs a warning when it falls back.

**Consequences.** + Everything runs and is tested anywhere. − Fallback results are not representative of the real models, so every report states which backends produced it.

---

## ADR-002: Fictional sample papers

**Context.** I could not download real papers, and redistributing real PDFs raises licensing questions.

**Decision.** Generate five clearly labelled fictional papers (every PDF says so in its footer) with known facts, and write evaluation questions against them.

**Consequences.** + Reproducible, with exact evidence labels, and nothing to license. − It is not real-paper data, and real PDFs (two columns, equations, tables) will parse less cleanly. The README says so.

---

## ADR-003: PyMuPDF with font-based heading detection

**Context.** Citations need section and page, and plain text extraction loses both.

**Decision.** Use PyMuPDF's span-level font size and bold flags, with number and name patterns as fallbacks.

**Consequences.** + Sections and pages are recovered without a model. − Heuristics, tested on generated PDFs only. Scanned papers need OCR, which is not included.

---

## ADR-004: ChromaDB for vectors, BM25 in process, LangChain only for splitting

**Context.** The brief suggested ChromaDB or FAISS and LangChain or LlamaIndex.

**Decision.** ChromaDB (persistent or in memory) with precomputed embeddings; the BM25 index and rank fusion are in Python; LangChain's `RecursiveCharacterTextSplitter` handles chunking. (KnowledgeFlow, the sibling project, uses LlamaIndex and Qdrant.)

**Consequences.** + Few moving parts, each easy to test. − Not an end-to-end LangChain pipeline, and the BM25 index is rebuilt on every library change.

---

## ADR-005: Heuristic paper analysis with optional LLM

**Context.** Summaries, comparison and gap detection are open-ended, and an LLM-only design could not run offline or be tested.

**Decision.** Rule-based extractors produce facts that are copied from the paper with section and page. An LLM, if configured, rewrites or synthesises from those facts and falls back to the rules on any failure.

**Consequences.** + Deterministic, testable, and every statement can be traced to a page. − Extractors need cue words, so unusual phrasing is missed. The gap themes are a lexicon, not clustering.

---

## ADR-006: Conversation memory scoped by cited papers

**Context.** A follow-up such as "What are its limitations?" has no searchable words.

**Decision.** Expand the question with the previous one and restrict retrieval to the papers cited in the last answer, unless the question names a paper.

**Consequences.** + Fixes pronoun follow-ups cheaply (R5). − If the previous answer cited the wrong paper the follow-up inherits the mistake. Memory lives in the API process.

---

## ADR-007: A conservative off-topic guard

**Context.** A lexical coverage threshold of 0.2 refused valid paraphrased questions while catching no unanswerable ones.

**Decision.** Only abstain when almost no query word (threshold 0.05) appears in the retrieved text; rely on the prompt's refusal rule with an LLM.

**Consequences.** + No false refusals in the experiments. − It does not catch unanswerable questions offline.
