# ResearchIQ: AI-Powered Research Paper Intelligence Platform

[![CI](https://github.com/anushav-20/researchiq/actions/workflows/ci.yml/badge.svg)](https://github.com/anushav-20/researchiq/actions/workflows/ci.yml)
![Tests](https://img.shields.io/badge/tests-77%20passing-brightgreen)
![Coverage](https://img.shields.io/badge/coverage-95%25-brightgreen)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20store-FF6446)
![LangChain](https://img.shields.io/badge/LangChain-text%20splitters-1C3C3C)

ResearchIQ helps researchers and students get through papers faster. Upload PDFs, then ask questions across them, compare methods and results, find research gaps, get structured summaries and search by meaning. Every answer cites the **paper, section and page**, and a groundedness check removes sentences the papers do not support.

It has four parts:

1. **Paper intelligence:** PDF parsing into title, authors, abstract, sections and pages.
2. **RAG pipeline:** hybrid retrieval (ChromaDB + BM25), reranking, conversation memory, citations and hallucination checks.
3. **Paper-level features:** summaries, side-by-side comparison with head-to-head results, research-gap detection and semantic search.
4. **Backend API and UI:** FastAPI and Streamlit, plus an experiment suite with MLflow tracking.

> **Stack:** Python · PyMuPDF · LangChain (text splitters) · ChromaDB · BM25 · BGE embeddings and BGE reranker · FastAPI · Streamlit · MLflow · RAGAS (optional) · pytest · ruff · GitHub Actions · Docker

**Runs with or without models:**

| Mode | What runs | Use it for |
| --- | --- | --- |
| **Offline** (default fallback) | LSA embeddings, lexical reranker, extractive answerer. No downloads, no API key | Trying it, tests, CI |
| **Full** | BGE embeddings + BGE cross-encoder + an LLM (Claude, GPT or local Llama 3.1 through Ollama) | Real use |

> **About the sample data and numbers.** The five sample papers are **fictional** (written for this repo and labelled as such in every PDF), because the sandbox that built this project could not download real papers. The experiment results were measured in offline mode on that small set, not with BGE or an LLM. They are real measurements but small ones; see [Results](#results) for what they do and do not show. PDF parsing has been tested on generated single-column PDFs only.

---

## Contents

- [Why I built this](#why-i-built-this)
- [Screenshots](#screenshots)
- [Features](#features)
- [How it works (diagrams)](#how-it-works)
- [Quick start](#quick-start)
- [Using the API](#using-the-api)
- [Results](#results)
- [Scripts](#scripts)
- [Project structure](#project-structure)
- [Architecture](#architecture)
- [Testing](#testing)
- [Security](#security)
- [Deployment](#deployment)
- [Configuration](#configuration)
- [Extending the project](#extending-the-project)
- [Future improvements](#future-improvements)
- [Further documentation](#further-documentation)

---

## Why I built this

Reading papers means hunting for the same few things: what problem, which method, which data, what numbers, what the authors admit they did not do. A generic PDF chatbot answers questions but ignores the structure that makes papers useful. I wanted a tool that:

- **Keeps structure:** sections and pages are preserved so every answer points to where it came from.
- **Does paper-specific work:** compares methods and results across papers, and collects limitations and future work into research gaps.
- **Handles real conversations:** "What are its limitations?" works because follow-ups are resolved against the previous turn.
- **Reduces hallucination in ways you can inspect:** grounded prompts, citation validation, a claim-level check and removal of unsupported sentences.
- **Is measured, not claimed:** an experiment suite compares embedding models, retrieval configurations, chunk sizes, scoping and memory, and reports the results that showed no gain.

## Screenshots

| Ask, with a follow-up question | Compare papers |
| --- | --- |
| ![Ask](docs/screenshots/ask.webp) | ![Compare](docs/screenshots/compare.webp) |

| Research gaps across papers |
| --- |
| ![Gaps](docs/screenshots/gaps.webp) |

Answers above come from the offline extractive answerer, which quotes sentences. With an LLM the same pipeline writes a synthesised answer from the same cited excerpts.

## Features

| Feature | What it does |
| --- | --- |
| **PDF intelligence** | PyMuPDF text with font information: title (largest text on page 1), authors, abstract, sections (numbered, known-name or bold/large headings) and page numbers; references are dropped |
| **RAG Q&A** | Hybrid retrieval, optional reranking, grounded generation across any set of papers |
| **Source citations** | Every sentence cites `[n]`, mapped to paper title, section and page, with the excerpt |
| **Paper comparison** | Methodology, datasets, baselines, key metrics and limitations side by side, plus a head-to-head table for datasets and metrics shared by all selected papers |
| **Research gap detection** | Limitation and future-work statements grouped into themes (generalisation, scale, deployment, assumptions, privacy, cost, richer components), ranked by how many papers share them |
| **Summaries** | Problem, contribution, method, data, results, limitations and future work, each copied from the paper with its page; LLM version if a model is configured |
| **Semantic search** | Passage search by meaning (vector), keywords (BM25) or both |
| **Hybrid search** | ChromaDB vectors + BM25 fused with Reciprocal Rank Fusion |
| **Reranking** | BGE cross-encoder, lexical fallback |
| **Hallucination reduction** | Evidence-only prompt, citation validation, claim-level support check with number matching, optional LLM judge, removal of unsupported sentences |
| **Conversation memory** | Follow-ups expanded with the previous question and scoped to the papers cited last time; naming a paper scopes the search to it |
| **Experiment tracking** | Embedding models, retrieval configurations, chunk sizes, scoping and memory compared, with MLflow |
| **Evaluation** | Recall@K, MRR, NDCG, hallucination detection rates and bootstrap confidence intervals; optional RAGAS |

## How it works

### 1. The big picture

```mermaid
flowchart LR
    PDF[Research paper PDFs] --> PARSE[PyMuPDF<br/>title · sections · pages]
    PARSE --> CHUNK[Section-aware chunks<br/>LangChain splitter]
    CHUNK --> EMB[Embeddings<br/>BGE / LSA]
    EMB --> VDB[(ChromaDB)]
    CHUNK --> BM[(BM25)]
    Q([Question + session]) --> MEM[Conversation memory<br/>+ paper scoping]
    MEM --> HY[Hybrid retrieval]
    VDB --> HY
    BM --> HY
    HY --> RR[Reranker]
    RR --> GEN[LLM or extractive answer]
    GEN --> CITE[Citations<br/>paper · section · page]
    CITE --> FAITH[Faithfulness check<br/>remove unsupported sentences]
    FAITH --> OUT([Answer])
    PARSE --> FEAT[Summaries · Comparison · Research gaps]
```

### 2. A follow-up question

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant M as Memory
    participant R as Retriever
    participant G as Generator
    participant F as Faithfulness check
    User->>M: "How much GPU memory does SparseTide save?"
    M->>R: scope: SparseTide (named in the question)
    R-->>G: top excerpts
    G-->>User: answer [1] (Results, p. 2)
    M->>M: remember question + cited paper
    User->>M: "What are its limitations?"
    M->>M: follow-up → add previous question,<br/>scope to SparseTide
    M->>R: "What are its limitations? (context: ...)"
    R-->>G: Limitations excerpts, p. 3
    G->>F: draft answer
    F-->>User: supported sentences only, with citations
```

### 3. Comparing papers

```mermaid
flowchart TD
    P1[Paper A] --> X1[Extract: method, datasets, baselines,<br/>first metric per results sentence]
    P2[Paper B] --> X2[Extract the same facts]
    X1 --> S[Shared datasets]
    X2 --> S
    S --> H[Head-to-head table<br/>dataset × metric × paper]
    X1 --> T[Side-by-side table]
    X2 --> T
    T --> N[Optional LLM narrative<br/>from these facts only]
```

## Quick start

Requires **Python 3.10+**.

### 1. Try it offline (no downloads, no API key)

```bash
pip install -e ".[dev,ui,tracking]"
researchiq add data/sample_papers
researchiq ask "Which datasets is SparseTide evaluated on?"
researchiq compare SparseTide LagMixer
researchiq gaps
researchiq summarize FedDrift
```

### 2. API and UI

```bash
researchiq serve                                    # http://localhost:8000/docs
streamlit run src/researchiq/ui/streamlit_app.py   # http://localhost:8501
```

### 3. Use the real models

```bash
pip install -e ".[models]"                # BGE embeddings + BGE cross-encoder (needs access to huggingface.co)
export ANTHROPIC_API_KEY=...              # or OPENAI_API_KEY, or run Ollama with `ollama pull llama3.1`
researchiq add path/to/your/papers
```

`RIQ_LLM_BACKEND=auto` picks Anthropic if its key is set, then OpenAI, then a reachable Ollama server, and otherwise the offline extractive answerer.

### 4. Docker

```bash
docker compose up --build                       # offline-capable image
WITH_MODELS=1 docker compose up --build         # bundles BGE embeddings and the BGE reranker
# UI → http://localhost:8501   API → http://localhost:8000/docs
```

## Using the API

```bash
curl -F "files=@data/sample_papers/sparsetide.pdf" localhost:8000/api/papers

curl -s localhost:8000/api/ask -H 'content-type: application/json' \
  -d '{"question": "How much GPU memory does SparseTide save?", "session_id": "demo"}'

curl -s localhost:8000/api/ask -H 'content-type: application/json' \
  -d '{"question": "What are its limitations?", "session_id": "demo"}'
```

Other routes: `/api/search`, `/api/papers/{id}/summary`, `POST /api/compare`, `POST /api/gaps`. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#7-api).

## Results

Run `researchiq eval` to reproduce everything below (a few seconds). Raw output: [`docs/results/experiments.json`](docs/results/experiments.json); full tables with confidence intervals: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

**Setup:** 5 fictional papers (40 chunks), 30 hand-written questions (23 factual or comparison, 4 follow-ups, 3 unanswerable). Offline backends: LSA embeddings, lexical reranker, extractive answerer. **BGE and LLM numbers are not in this repo yet**; run `make eval-bge`.

| Experiment | Result |
| --- | --- |
| **Embedding models** | LSA MRR 0.774 vs hashing 0.693 (intervals overlap). BGE not measured |
| **Semantic vs BM25 vs hybrid** | No measurable difference (MRR 0.774, 0.792, 0.782) |
| **Reranking** | The offline lexical reranker made things **worse** (MRR 0.710); the BGE cross-encoder is unmeasured |
| **Chunk size** | 300 characters worse (Recall@5 0.848 vs 0.891); 700 and 1,200 are identical because every section is shorter than 700 characters |
| **Scoping to named papers** | No measurable effect (MRR 0.782 vs 0.783) |
| **Conversation memory** | On 4 follow-ups, MRR 0.196 → 0.625 (n = 4: a demonstration, not an estimate) |
| **Hallucination detection** | 0 of 17 faithful claims flagged; 15 of 15 changed-number and 17 of 17 wrong-paper claims caught. These corruptions are easy by construction, so this checks the mechanism, not real-world recall |
| **RAGAS** | Not run (needs a judge LLM) |

With only 23 retrieval questions the 95% intervals are wide, so this benchmark cannot rank the retrieval strategies. Its use is catching regressions and demonstrating the memory and verification mechanisms.

## Scripts

| Command | Description |
| --- | --- |
| `make install` / `make install-models` | Install with dev, UI and tracking extras / add BGE models |
| `make test` | Tests with coverage (fails under 80%) |
| `make lint` / `make format` | ruff lint and format |
| `make check` | **Everything CI runs**: lint → format check → tests |
| `make eval` / `make eval-bge` | Run the experiments with the configured / the BGE backends, logged to MLflow |
| `make papers` | Regenerate the fictional sample papers and the evaluation set |
| `researchiq add / ask / search / summarize / compare / gaps / eval / serve` | CLI |
| `mlflow ui --backend-store-uri sqlite:///mlflow.db` | Browse logged experiment runs |

## Project structure

```
src/researchiq/
├── ingestion/pdf.py   # PyMuPDF: title, authors, abstract, sections, pages
├── chunking/          # LangChain recursive splitter, section by section
├── embeddings/        # BGE, LSA (offline), hashing (tests)
├── retrieval/         # PaperIndex (library + BM25 + ChromaDB), fusion, retriever, rerankers
├── research/          # memory, summarize, compare, gaps
├── generation/        # LLM clients (Anthropic, OpenAI, Ollama), answerers, citations
├── verification/      # faithfulness check
├── evaluation/        # metrics, experiments, report, MLflow tracking
├── api/               # FastAPI app
├── ui/                # Streamlit app
├── pipeline.py        # ResearchIQ: ask() and the paper-level features
└── cli.py
data/sample_papers/    # 5 fictional papers (PDF)
data/eval/qa.jsonl     # 30 questions with evidence sentences
scripts/               # builds the papers and the evaluation set
tests/
docs/                  # ARCHITECTURE, DECISIONS, EXPERIMENTS, results, screenshots
```

## Architecture

Every stage sits behind a switch in `AskConfig`, which is how the experiments isolate one change at a time. Models are behind small interfaces (`Embedder`, `Reranker`, `LLM`, `Answerer`), each with an offline fallback.

Paper-level features use rule-based extractors that copy sentences from the paper together with their section and page; an LLM, if configured, only summarises or synthesises from those facts and falls back to the rules on failure. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the ingestion rules, question flow, feature algorithms and API, and [`docs/DECISIONS.md`](docs/DECISIONS.md) for the reasoning.

## Testing

**77 tests, 95% line coverage** (CI gate: 80%). Nothing needs a network:

| Layer | Examples |
| --- | --- |
| **PDF parsing** | Title, authors, sections and pages of the sample papers; heading detection by font size and bold on a hand-built PDF; references excluded; corrupt and blank files |
| **Chunking** | Section boundaries, size limit, and a test that every labelled evidence sentence survives PDF parsing and chunking |
| **Retrieval** | BM25 maths, RRF and weighted fusion, library add / remove / replace / persist, paper scoping |
| **Research features** | Dataset and metric extraction for all five papers, head-to-head table, gap themes, summaries with pages, LLM paths and their fallbacks |
| **Q&A** | Citations with paper, section and page; named-paper scoping; follow-ups through memory; removal of an injected hallucinated sentence; abstention; empty library |
| **Generation** | Citation validation, extractive answerer, Anthropic / OpenAI / Ollama request shapes with a mocked HTTP transport, retries |
| **Evaluation** | Metrics checked by hand, the whole experiment suite, MLflow logging, dataset consistency |
| **API and CLI** | Upload rules, size limit, path stripping, API key, sessions with separate memory, every route |

```bash
make test
```

The LLM clients are tested against mocked responses only. They were **not** exercised against the live Anthropic, OpenAI or Ollama services while building this.

## Security

- **Uploads:** PDF only, size limit (`RIQ_MAX_UPLOAD_MB`), file names reduced to their base name, PDFs parsed in memory, generic error on parse failure.
- **API key:** if `RIQ_API_KEY` is set, every route except `/api/health` needs `X-API-Key` (constant-time comparison). It is a shared secret, not multi-user access control.
- **Prompt injection:** the prompt confines the model to numbered excerpts and invalid citation markers are removed, but a malicious PDF can still try to steer the model. Treat uploads as untrusted if anyone can upload.
- **Sessions:** conversation memory lives in the API process (at most 200 sessions, least recently used evicted) and is keyed by a client-chosen `session_id`, so use unguessable ids if several users share a server.
- **Secrets:** read from the environment only; `.env` is git-ignored.
- **Container:** non-root user, `/data` is the only writable path.

## Deployment

| Target | How |
| --- | --- |
| **Docker Compose** | `docker compose up --build` runs the API (with embedded, persistent ChromaDB) and the UI |
| **AWS (ECS Fargate)** | Push the image to ECR and run `api` and `ui` as two Fargate services behind an Application Load Balancer, with an EFS volume at `/data` for ChromaDB and the library file. Set the LLM key (from Secrets Manager) and `RIQ_API_KEY` as task environment variables. Use the `WITH_MODELS=1` image so BGE is baked in. Run a single API task, because memory and the library are not shared between replicas |
| **Single EC2 instance** | Install Docker, clone the repo and run `docker compose up -d` behind a TLS reverse proxy |

I have **not deployed this to AWS**; the steps are the intended setup, not a tested one.

**CI** (`.github/workflows/ci.yml`) runs on every push and pull request: ruff lint and format check, tests with the coverage gate on Python 3.10 and 3.12, the experiment suite (results uploaded as an artifact) and a Docker build with a health-check smoke test.

## Configuration

All settings are `RIQ_*` environment variables (see [`.env.example`](.env.example)):

| Variable | Default | Purpose |
| --- | --- | --- |
| `RIQ_EMBEDDING_BACKEND` | `auto` | `auto`, `bge`, `lsa`, `hashing` (`auto` falls back to `lsa` with a warning) |
| `RIQ_RERANKER_BACKEND` | `auto` | `auto`, `bge`, `lexical`, `none` |
| `RIQ_LLM_BACKEND` | `auto` | `auto`, `anthropic`, `openai`, `ollama`, `extractive` |
| `RIQ_CHROMA_PATH` | `./storage/chroma` | ChromaDB directory (`""` = in memory) |
| `RIQ_CHUNK_CHARS` / `RIQ_CHUNK_OVERLAP_CHARS` | `700` / `100` | Chunk size in characters |
| `RIQ_TOP_K` | `5` | Excerpts passed to the generator |
| `RIQ_MEMORY_TURNS` | `6` | Turns kept per conversation |
| `RIQ_API_KEY` | unset | Require `X-API-Key` on the API |

## Extending the project

- **New gap theme:** pass your own `{theme: cue words}` dict to `detect_gaps(themes=...)`.
- **New extractor:** add a function in `research/` that copies sentences with their section and page.
- **LLM provider:** subclass `LLM` in `generation/llm.py` and add it to `build_llm`.
- **Your own evaluation set:** write a JSONL file like `data/eval/qa.jsonl` and run `researchiq eval --papers <dir> --qa <file>`.

## Future improvements

In priority order:

1. **Run the BGE and LLM experiments** (and RAGAS) and add them next to the offline ones. The harness is ready; the numbers are missing.
2. **Real papers:** test and harden the parser on two-column arXiv PDFs, equations and tables; add OCR for scanned PDFs.
3. **A larger benchmark** so retrieval strategies can actually be ranked.
4. **Learned gap detection:** cluster limitation sentences with embeddings and have an LLM name the themes, instead of the cue-word lexicon.
5. **Citation-graph features** and cross-paper contradiction detection.
6. **Per-user libraries and authentication**, and memory shared across replicas.
7. **Streaming answers.**

## Further documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): ingestion rules, question flow, feature algorithms, API
- [`docs/DECISIONS.md`](docs/DECISIONS.md): architecture decision records
- [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md): every experiment table, with caveats and interpretation
- [`CONTRIBUTING.md`](CONTRIBUTING.md): workflow, conventions and the pull request checklist
- [`CHANGELOG.md`](CHANGELOG.md)
