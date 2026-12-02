"""The experiment suite behind docs/EXPERIMENTS.md. Run with ``researchiq eval``."""

from __future__ import annotations

import platform
import re
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__
from ..chunking import PaperChunker
from ..config import Settings
from ..embeddings import build_embedder
from ..ingestion import load_papers_dir
from ..pipeline import AskConfig, ResearchIQ
from ..retrieval import ChromaStore, LexicalReranker, PaperIndex, Reranker, build_reranker
from ..schemas import ContextBlock
from ..verification import FaithfulnessChecker
from .dataset import QAItem, chunk_contains, load_qa
from .metrics import hit_at_k, mrr, ndcg_at_k, recall_at_k, token_f1
from .tracking import Tracker

KS = (1, 3, 5, 10)


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    arr = np.asarray(values)
    means = rng.choice(arr, size=(n, len(arr)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


@dataclass
class RunResult:
    group: str
    name: str
    params: dict[str, Any]
    metrics: dict[str, float] = field(default_factory=dict)
    ci: dict[str, tuple[float, float]] = field(default_factory=dict)
    latency_ms: dict[str, float] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


def perturb_numbers(sentence: str) -> str | None:
    """Change the first number in a sentence (0.412 -> 0.512, 62% -> 72%): a plausible, subtle hallucination."""
    match = re.search(r"\d+(?:\.\d+)?", sentence)
    if not match:
        return None
    digits = match.group(0)
    first = str((int(digits[0]) + 1) % 10)
    if first == digits[0]:
        first = "9"
    return sentence[: match.start()] + first + digits[1:] + sentence[match.end() :]


class ExperimentRunner:
    def __init__(
        self, papers_dir: str | Path, qa_path: str | Path, settings: Settings | None = None, repeats: int = 3
    ) -> None:
        base = settings or Settings.from_env()
        self.settings = replace(base, chroma_path="", llm_backend="extractive", data_dir=Path("./storage"))
        self.docs = load_papers_dir(papers_dir)
        self.qa = load_qa(qa_path)
        self.answerable = [q for q in self.qa if q.answerable]
        self.repeats = repeats
        self._shared_embedder = build_embedder(self.settings)
        self._reranker: Reranker | None = None

    def build(self, backend: str | None = None, chunk_chars: int | None = None) -> ResearchIQ:
        settings = replace(self.settings, embedding_backend=backend or self.settings.embedding_backend)
        if backend and backend != self.settings.embedding_backend:
            embedder = build_embedder(settings)
        else:
            embedder = (
                build_embedder(settings) if self._shared_embedder.requires_fit else self._shared_embedder
            )
        chunker = PaperChunker(chunk_chars or settings.chunk_chars, settings.chunk_overlap_chars)
        index = PaperIndex(
            settings, embedder=embedder, chunker=chunker, store=ChromaStore(settings.collection)
        )
        index.add_papers(self.docs)
        if self._reranker is None:
            probe = build_reranker(settings, index.bm25.idf)
            self._reranker = None if isinstance(probe, LexicalReranker) else probe
        reranker = self._reranker or LexicalReranker(index.bm25.idf)
        return ResearchIQ(settings, index=index, reranker=reranker, use_llm_from_settings=False)

    def describe(self, riq: ResearchIQ) -> dict[str, Any]:
        return {
            "researchiq_version": __version__,
            "python": platform.python_version(),
            "embedder": riq.index.embedder.name,
            "reranker": riq.reranker.name,
            "answerer": "extractive (no LLM)",
            "papers": len(self.docs),
            "chunks": len(riq.index),
            "questions": len(self.qa),
            "answerable": len(self.answerable),
            "unanswerable": len(self.qa) - len(self.answerable),
        }

    # ------------------------------------------------------------------ retrieval
    def run_retrieval(
        self,
        group: str,
        name: str,
        riq: ResearchIQ,
        cfg: AskConfig,
        params: dict[str, Any],
        items: list[QAItem] | None = None,
        with_memory: bool = False,
    ) -> RunResult:
        items = items or [q for q in self.answerable if q.type != "followup"]
        rows, latencies = [], []
        for q in items:
            total_relevant = sum(any(chunk_contains(c.text, e) for e in q.evidence) for c in riq.index.chunks)
            timings = []
            retrieved = []
            for _ in range(self.repeats):
                memory = riq.new_memory() if with_memory else None
                if memory is not None:
                    for prev_q, prev_a in q.history:
                        # earlier turns are answered by the system so the memory knows which papers were discussed
                        riq.ask(prev_q, memory, cfg)
                        if not memory.turns:
                            memory.add(prev_q, prev_a, [])
                t = time.perf_counter()
                _, _, retrieved, _ = riq.retrieve_for(q.question, memory, cfg)
                timings.append(time.perf_counter() - t)
            latencies.append(statistics.median(timings) * 1000)
            texts = [r.chunk.text for r in retrieved]
            row = {f"recall@{k}": recall_at_k(texts, q.evidence, k) for k in KS}
            row["mrr"] = mrr(texts, q.evidence)
            row["ndcg@10"] = ndcg_at_k(texts, q.evidence, 10, total_relevant)
            row["hit@1"] = hit_at_k(texts, q.evidence, 1)
            rows.append(row)
        metrics = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        ci = {k: bootstrap_ci([r[k] for r in rows]) for k in ("recall@5", "mrr")}
        latency = {"p50": float(np.percentile(latencies, 50)), "p95": float(np.percentile(latencies, 95))}
        return RunResult(
            group, name, params, metrics, ci, latency, {"n": len(rows), "chunks": len(riq.index)}
        )

    # ------------------------------------------------------------------ hallucination detection
    def run_hallucination(self, riq: ResearchIQ) -> RunResult:
        """Can the faithfulness checker tell supported claims from corrupted ones?

        For each answerable question, the retrieved top-5 chunks are the context. A true evidence sentence is the
        faithful claim. Corrupted claims: (a) the same sentence with its first number changed, (b) an evidence sentence
        from another paper that is not in the context (a claim attributed to the wrong source).
        """
        checker = FaithfulnessChecker(riq.settings.faithfulness_threshold)
        cfg = AskConfig(top_k=5, rerank=False)
        faithful, perturbed, foreign = [], [], []
        pool = [(q, e) for q in self.answerable if q.type == "factual" for e in q.evidence]
        for q in self.answerable:
            if q.type != "factual":
                continue
            _, _, retrieved, _ = riq.retrieve_for(q.question, None, cfg)
            blocks = [ContextBlock(i, r.chunk, r.chunk.text) for i, r in enumerate(retrieved, 1)]
            context = " ".join(b.text for b in blocks)
            evidence = next((e for e in q.evidence if chunk_contains(context, e)), None)
            if evidence is None:
                continue
            faithful.append(checker.check(evidence, blocks).score < 1.0)
            bad = perturb_numbers(evidence)
            if bad:
                perturbed.append(checker.check(bad, blocks).score < 1.0)
            other = next((e for _, e in pool if not chunk_contains(context, e) and e != evidence), None)
            if other:
                foreign.append(checker.check(other, blocks).score < 1.0)
        pct = lambda xs: float(np.mean(xs)) if xs else 0.0  # noqa: E731
        metrics = {
            "false_flag_rate_faithful": pct(faithful),
            "detect_number_change": pct(perturbed),
            "detect_wrong_source_claim": pct(foreign),
        }
        return RunResult(
            "R6 hallucination",
            "Lexical faithfulness checker",
            {"threshold": riq.settings.faithfulness_threshold},
            metrics,
            {
                k: bootstrap_ci([float(x) for x in v])
                for k, v in (
                    ("false_flag_rate_faithful", faithful),
                    ("detect_number_change", perturbed),
                    ("detect_wrong_source_claim", foreign),
                )
            },
            extra={
                "n_faithful": len(faithful),
                "n_number_change": len(perturbed),
                "n_wrong_source": len(foreign),
            },
        )

    # ------------------------------------------------------------------ end to end
    def run_end_to_end(self, riq: ResearchIQ) -> RunResult:
        cfg = AskConfig(top_k=5)
        rows, totals, abstain = [], [], []
        for q in self.qa:
            memory = riq.new_memory() if q.type == "followup" else None
            for prev_q, _ in q.history:
                riq.ask(prev_q, memory, cfg)
            t = time.perf_counter()
            res = riq.ask(q.question, memory, cfg)
            totals.append((time.perf_counter() - t) * 1000)
            if not q.answerable:
                abstain.append(float(res.abstained))
                continue
            context = " ".join(b.text for b in res.contexts)
            rows.append(
                {
                    "evidence_in_context": float(np.mean([chunk_contains(context, e) for e in q.evidence])),
                    "answer_f1": token_f1(res.answer, q.reference_answer),
                    "faithfulness": res.faithfulness.score if res.faithfulness else 0.0,
                    "false_abstain": float(res.abstained),
                    "context_tokens": float(res.tokens.get("context", 0)),
                }
            )
        metrics = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        metrics["abstain_on_unanswerable"] = float(np.mean(abstain)) if abstain else 0.0
        return RunResult(
            "R7 end-to-end",
            "Full pipeline (extractive answerer)",
            {},
            metrics,
            {k: bootstrap_ci([r[k] for r in rows]) for k in ("evidence_in_context", "answer_f1")},
            {"p50": float(np.percentile(totals, 50)), "p95": float(np.percentile(totals, 95))},
            {"n": len(rows)},
        )

    # ------------------------------------------------------------------ the suite
    def run_all(
        self, tracker: Tracker | None = None, progress: Callable[[str], None] | None = None
    ) -> dict[str, Any]:
        say = progress or (lambda _m: None)
        out: list[RunResult] = []

        def record(r: RunResult) -> None:
            out.append(r)
            if tracker:
                tracker.log_run(
                    f"{r.group}/{r.name}",
                    r.params,
                    {**r.metrics, **{f"latency_{k}_ms": v for k, v in r.latency_ms.items()}},
                    {"group": r.group},
                )
            say(
                f"  {r.group:<18} {r.name:<36} "
                + "  ".join(f"{k}={v:.3f}" for k, v in list(r.metrics.items())[:6])
            )

        base = self.build()
        env = self.describe(base)
        say(f"environment: {env}")
        raw = {"rerank": False, "use_memory": False, "scope_by_mention": False, "verify": False, "top_k": 10}

        say("R1 embedding model (semantic search only, ChromaDB)")
        backends = ["hashing", "lsa"] + (
            ["bge"] if base.index.embedder.name not in ("lsa", "hashing") else []
        )
        for backend in backends:
            riq = self.build(backend)
            record(
                self.run_retrieval(
                    "R1 embedding",
                    f"{riq.index.embedder.name} (vector only)",
                    riq,
                    AskConfig(**raw, mode="vector"),
                    {"embedder": riq.index.embedder.name},
                )
            )

        say("R2 retrieval configuration")
        for name, mode, rerank in (
            ("Semantic only", "vector", False),
            ("BM25 only", "bm25", False),
            ("Hybrid (RRF)", "hybrid", False),
            ("Hybrid + reranker", "hybrid", True),
        ):
            record(
                self.run_retrieval(
                    "R2 retrieval",
                    name,
                    base,
                    AskConfig(**{**raw, "rerank": rerank}, mode=mode),
                    {"mode": mode, "rerank": rerank},
                )
            )

        say("R3 chunk size (hybrid)")
        for chars in (300, 700, 1200):
            riq = self.build(chunk_chars=chars)
            r = self.run_retrieval(
                "R3 chunk size", f"{chars} characters", riq, AskConfig(**raw), {"chunk_chars": chars}
            )
            r.extra["mean_chunk_chars"] = float(np.mean([len(c.text) for c in riq.index.chunks]))
            record(r)

        say("R4 scoping retrieval to papers named in the question")
        for name, scope in (("No scoping", False), ("Scope to named papers", True)):
            record(
                self.run_retrieval(
                    "R4 scoping",
                    name,
                    base,
                    AskConfig(**{**raw, "scope_by_mention": scope}),
                    {"scope": scope},
                    [q for q in self.answerable if q.type in ("factual", "comparison")],
                )
            )

        say("R5 conversation memory (follow-up questions only)")
        follow = [q for q in self.answerable if q.type == "followup"]
        for name, mem in (("No memory", False), ("With memory", True)):
            record(
                self.run_retrieval(
                    "R5 memory",
                    name,
                    base,
                    AskConfig(**{**raw, "use_memory": mem, "scope_by_mention": mem, "top_k": 5}),
                    {"memory": mem},
                    follow,
                    with_memory=mem,
                )
            )

        say("R6 hallucination detection")
        record(self.run_hallucination(base))
        say("R7 end to end")
        record(self.run_end_to_end(base))
        return {"environment": env, "runs": [asdict(r) for r in out]}
