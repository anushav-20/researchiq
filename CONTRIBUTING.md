# Contributing

## Workflow

1. Create a branch from `main`: `feat/two-column-parsing`, `fix/heading-detection`, `docs/readme`.
2. Make your change with tests.
3. Run `make check` (ruff lint and format, tests with an 80% coverage gate). It is exactly what CI runs.
4. Open a pull request using the checklist below.

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/).

## Where does my code go?

| You're adding… | Put it in |
| --- | --- |
| PDF parsing rules | `ingestion/pdf.py` (add a PDF built with PyMuPDF or ReportLab to the tests) |
| A paper-level feature | `research/` and a method on `ResearchIQ` plus an API route |
| An embedding or reranker backend | `embeddings/` or `retrieval/reranker.py` + the factory |
| An LLM provider | `generation/llm.py` (plain `httpx`, accept a `client` so tests can mock it) |
| An experiment | `evaluation/experiments.py` and a table in `evaluation/report.py` |

## Conventions

- Every stage must work offline (add a fallback) and have a test that needs no network.
- Extractors must copy text from the paper with its page, never paraphrase.
- Do not report a metric you did not measure. Experiments must state which backends produced them.

## Pull request checklist

- [ ] `make check` passes
- [ ] New logic has unit tests
- [ ] If retrieval or extraction changed, `researchiq eval` was re-run and `docs/EXPERIMENTS.md` updated
- [ ] No secrets and no real copyrighted papers in `data/`
- [ ] Docs updated
