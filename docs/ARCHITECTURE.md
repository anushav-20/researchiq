# Architecture

The deeper reference for someone about to change the code. The [README](../README.md) gives the overview.

## 1. Goals

1. **Every claim is traceable**: every answer sentence cites a paper, section and page, and a check flags or removes unsupported sentences.
2. **Paper-level features, not just chat**: summaries, comparisons and research gaps are built from the structure of the papers.
3. **Runs offline** (LSA embeddings, lexical reranker, extractive answerer) and uses BGE and an LLM when available.
4. **Every stage is switchable and measured** with `AskConfig` and the experiment suite.

## 2. Modules

```
src/researchiq/
├── ingestion/pdf.py      PyMuPDF: title, authors, abstract, sections, pages; references dropped
├── chunking/             LangChain RecursiveCharacterTextSplitter, section by section
├── embeddings/           BGE (sentence-transformers), LSA (offline), hashing (tests)
├── retrieval/            PaperIndex (library + BM25 + ChromaDB), hybrid fusion, retriever, rerankers
├── research/             memory.py, summarize.py, compare.py, gaps.py
├── generation/           LLM clients (Anthropic, OpenAI, Ollama), answerers, citations
├── verification/         claim-level faithfulness check
├── evaluation/           metrics, experiments, report, MLflow tracking
├── pipeline.py           ResearchIQ: ask() and the paper-level features
├── api/app.py            FastAPI service
└── ui/                   Streamlit app
```

## 3. Ingestion

```mermaid
flowchart LR
    P[PDF bytes] --> M[PyMuPDF text dict<br/>font size, bold, position]
    M --> B[Body font = most common size]
    M --> T[Title = largest text on page 1]
    M --> H{Heading?<br/>numbered, known name,<br/>or bold / larger and short}
    H --> S[Sections: heading, text, page]
    S --> R[Drop References]
    R --> C[Chunker per section]
    C --> E[Embed with title + section]
    E --> V[(ChromaDB)]
    C --> K[(BM25)]
```

Heading rules in order: a numbered line (`3 Method`), a well-known name (`Abstract`, `Conclusion`) or a short line that is bold or at least 15% larger than the body text. Sections that continue onto another page are split so each has one page for citations.

## 4. Question flow

```mermaid
flowchart TD
    Q[Question + session id] --> MEM{Follow-up?}
    MEM -->|yes| EXP[Add previous question,<br/>scope to papers cited last time]
    MEM -->|no| NAME{Names a paper?}
    NAME -->|yes| SC[Scope to those papers]
    NAME -->|no| ALL[Search all papers]
    EXP --> RET
    SC --> RET
    ALL --> RET[Hybrid retrieval: ChromaDB + BM25 + RRF]
    RET --> RR[Reranker]
    RR --> COV{Evidence coverage?}
    COV -->|almost none| AB[Abstain]
    COV -->|ok| GEN[LLM or extractive answer]
    GEN --> CIT[Validate / add citations]
    CIT --> FC[Faithfulness check]
    FC --> STRIP[Remove unsupported sentences]
    STRIP --> OUT[Answer + citations + trace]
```

## 5. Paper-level features

| Feature | How it works | With an LLM |
| --- | --- | --- |
| **Summary** | Picks sentences from the matching sections by cue words (problem from abstract/introduction, method from Method, results with numbers from Results, limitations from Limitations, future work). Each carries its section and page | Asks for a JSON summary; falls back to the extractive one on any failure |
| **Comparison** | Extracts datasets (`We evaluate on X, Y and Z`), baselines, and the first metric value in each results sentence; intersects datasets; builds a head-to-head table on shared datasets and metrics | Adds a short narrative written from those facts only |
| **Research gaps** | Collects limitation and future-work sentences, assigns them to themes by cue words (generalisation, scale, deployment, assumptions, privacy, cost, richer components), and ranks themes by how many papers share them | Suggests directions based on the grouped statements |
| **Semantic search** | Hybrid, vector or BM25 passage search, optionally scoped to papers | - |

These are heuristics tuned on the five fixture papers. Different phrasing in real papers will need different cues, and every extractor is covered by a test on the fixtures only.

## 6. Hallucination reduction

1. The prompt allows only the numbered excerpts and requires a citation after every sentence.
2. Invalid citation markers are removed, and sentences without one get the best-supporting excerpt or stay bare.
3. Each sentence is checked against the excerpts (term overlap plus an exact check on numbers); optionally an LLM judge must agree.
4. With `strip_unsupported` (the default) unsupported sentences are removed from the answer and listed in `removed_unsupported_claims`.
5. If almost no query word appears in the retrieved text the system says it could not find the answer.

## 7. API

| Method and path | Purpose |
| --- | --- |
| `GET /api/health` | status, counts, active embedder, reranker, LLM |
| `GET /api/papers` / `POST /api/papers` / `DELETE /api/papers/{id}` | manage the library (PDF only) |
| `POST /api/ask` | question with optional `session_id` (conversation memory) and `paper_ids` |
| `DELETE /api/sessions/{id}` | forget a conversation |
| `GET /api/search?q=&k=&mode=` | passage search |
| `GET /api/papers/{id}/summary` | structured summary |
| `POST /api/compare` | compare 2 to 10 papers |
| `POST /api/gaps` | research gaps for some or all papers |

If `RIQ_API_KEY` is set, every route except `/api/health` needs an `X-API-Key` header. Memory is kept in the API process (up to 200 sessions, least recently used evicted), so it is not shared between replicas.
