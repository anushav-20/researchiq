# Changelog

All notable changes are documented here. Format based on [Keep a Changelog](https://keepachangelog.com/).

## [1.0.0] – 2026-12-02

### Added

- PDF ingestion with PyMuPDF: title, authors, abstract, sections and page numbers; references excluded
- Section-aware chunking with LangChain's recursive splitter; ChromaDB vector store; in-process BM25; hybrid retrieval with RRF
- BGE embeddings and BGE cross-encoder reranking, with offline LSA and lexical fallbacks
- Grounded Q&A with paper, section and page citations; claim-level faithfulness check; removal of unsupported sentences
- Conversation memory for follow-up questions, and scoping to papers named in the question
- Structured paper summaries, side-by-side comparison with head-to-head results, research-gap detection, semantic search
- Anthropic, OpenAI and Ollama clients
- FastAPI service, Streamlit UI, Docker Compose, CI
- Experiment suite (embedding models, retrieval configurations, chunk size, scoping, memory, hallucination detection) with MLflow tracking
- Five fictional sample papers and a 30-question evaluation set
