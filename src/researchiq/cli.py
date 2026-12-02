"""Command-line interface: add, ask, search, summarize, compare, gaps, eval, serve."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

from .config import Settings


def _riq(persist: bool = True):
    from .pipeline import ResearchIQ

    riq = ResearchIQ(Settings.from_env())
    if persist:
        riq.index.load()
    return riq


def _resolve(riq, ref: str) -> str:
    """Accept a paper id, a filename, or a short name such as 'SparseTide'."""
    for pid, rec in riq.index.papers.items():
        if ref in (pid, rec.name, Path(rec.name).stem) or rec.title.lower().startswith(ref.lower()):
            return pid
    raise SystemExit(
        f"No paper matches '{ref}'. Known: {', '.join(r.name for r in riq.index.papers.values())}"
    )


def cmd_add(args: argparse.Namespace) -> int:
    riq = _riq()
    path = Path(args.path)
    records = riq.add_directory(path) if path.is_dir() else [riq.add_pdf(path)]
    riq.index.save()
    for r in records:
        print(f"{r.title[:70]:<70} pages={r.n_pages} sections={r.n_sections} chunks={r.n_chunks}")
    print(
        f"library: {len(riq.index.papers)} papers, {len(riq.index)} chunks · embedder={riq.index.embedder.name} reranker={riq.reranker.name}"
    )
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    riq = _riq()
    result = riq.ask(args.question, paper_ids=[_resolve(riq, p) for p in args.paper or []] or None)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0
    print(result.answer)
    for c in result.citations:
        print(f"  [{c.n}] {c.doc} › {c.section}" + (f", p.{c.page}" if c.page else ""))
    if result.faithfulness:
        print(
            f"\nfaithfulness={result.faithfulness.score:.2f} latency={result.timings['total'] * 1000:.0f} ms"
        )
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    for r in _riq().search(args.query, args.k):
        print(
            f"{r.score:.3f}  {r.chunk.doc_name[:40]} › {r.chunk.section} (p.{r.chunk.page})\n       {r.chunk.text[:150]}"
        )
    return 0


def cmd_summarize(args: argparse.Namespace) -> int:
    riq = _riq()
    print(riq.summarize(_resolve(riq, args.paper)).to_markdown())
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    riq = _riq()
    print(riq.compare([_resolve(riq, p) for p in args.papers]).to_markdown())
    return 0


def cmd_gaps(args: argparse.Namespace) -> int:
    riq = _riq()
    print(riq.research_gaps([_resolve(riq, p) for p in args.papers] or None).to_markdown())
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from .evaluation.experiments import ExperimentRunner
    from .evaluation.report import render_report
    from .evaluation.tracking import Tracker

    settings = Settings.from_env()
    if args.embedding:
        settings = replace(settings, embedding_backend=args.embedding)
    if args.reranker:
        settings = replace(settings, reranker_backend=args.reranker)
    results = ExperimentRunner(args.papers, args.qa, settings, args.repeats).run_all(
        Tracker(use_mlflow=args.mlflow), print
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "experiments.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out / "experiments.md").write_text(render_report(results), encoding="utf-8")
    print(f"\nwrote {out / 'experiments.json'} and {out / 'experiments.md'}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("researchiq.api.app:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="researchiq", description="Research paper intelligence")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("add", help="add a PDF or a folder of PDFs to the library")
    p.add_argument("path")
    p.set_defaults(func=cmd_add)
    p = sub.add_parser("ask", help="ask a question across the library")
    p.add_argument("question")
    p.add_argument("--paper", action="append", help="restrict to a paper (id, filename or name); repeatable")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_ask)
    p = sub.add_parser("search", help="semantic search over passages")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=5)
    p.set_defaults(func=cmd_search)
    p = sub.add_parser("summarize", help="structured summary of one paper")
    p.add_argument("paper")
    p.set_defaults(func=cmd_summarize)
    p = sub.add_parser("compare", help="compare two or more papers")
    p.add_argument("papers", nargs="+")
    p.set_defaults(func=cmd_compare)
    p = sub.add_parser("gaps", help="detect research gaps across papers")
    p.add_argument("papers", nargs="*")
    p.set_defaults(func=cmd_gaps)
    p = sub.add_parser("eval", help="run the experiment suite")
    p.add_argument("--papers", default="data/sample_papers")
    p.add_argument("--qa", default="data/eval/qa.jsonl")
    p.add_argument("--out", default="docs/results")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--embedding", choices=["auto", "bge", "lsa", "hashing"])
    p.add_argument("--reranker", choices=["auto", "bge", "lexical", "none"])
    p.add_argument("--mlflow", action="store_true", help="log runs to MLflow (SQLite store ./mlflow.db)")
    p.set_defaults(func=cmd_eval)
    p = sub.add_parser("serve", help="start the FastAPI server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true")
    p.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
