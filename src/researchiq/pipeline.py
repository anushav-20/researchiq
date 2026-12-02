"""The ResearchIQ pipeline: resolve → retrieve → rerank → generate → cite → verify, plus paper-level features."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import Settings
from .generation import (
    NO_ANSWER,
    Answerer,
    Citation,
    ExtractiveAnswerer,
    LLMAnswerer,
    build_citations,
    build_llm,
    ensure_citations,
)
from .generation.llm import LLM
from .ingestion import load_paper_bytes, load_paper_path, load_papers_dir
from .research import (
    ConversationMemory,
    GapReport,
    PaperComparison,
    PaperSummary,
    compare_papers,
    detect_gaps,
    mentioned_papers,
    summarize_paper,
)
from .retrieval import PaperIndex, PaperRecord, Reranker, RetrievalParams, Retriever, build_reranker
from .schemas import ContextBlock, Retrieved
from .textutils import content_terms, count_tokens, split_sentences
from .verification import FaithfulnessChecker, FaithfulnessReport
from .verification.faithfulness import strip_markers

EMPTY_REPLY = "No papers have been uploaded yet. Upload some PDFs first."


@dataclass
class AskConfig:
    """Switches for every stage; the experiments toggle these one at a time."""

    mode: str = "hybrid"  # vector | bm25 | hybrid
    fusion: str = "rrf"
    candidate_k: int = 20
    top_k: int = 5
    rerank: bool = True
    scope_by_mention: bool = True  # restrict retrieval to papers named in the question
    use_memory: bool = True
    verify: bool = True
    strip_unsupported: bool = True  # hallucination reduction: drop sentences the context does not support
    abstain: bool = True


@dataclass
class AskResult:
    question: str
    standalone: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    retrieved: list[Retrieved] = field(default_factory=list)
    contexts: list[ContextBlock] = field(default_factory=list)
    faithfulness: FaithfulnessReport | None = None
    removed_claims: list[str] = field(default_factory=list)
    scoped_to: list[str] = field(default_factory=list)
    abstained: bool = False
    coverage: float = 1.0
    model: str = "extractive"
    timings: dict[str, float] = field(default_factory=dict)
    tokens: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "question": self.question,
            "standalone": self.standalone,
            "answer": self.answer,
            "abstained": self.abstained,
            "citations": [c.to_dict() for c in self.citations],
            "scoped_to": self.scoped_to,
            "retrieved": [r.brief() for r in self.retrieved],
            "faithfulness": self.faithfulness.to_dict() if self.faithfulness else None,
            "removed_unsupported_claims": self.removed_claims,
            "evidence_coverage": round(self.coverage, 3),
            "model": self.model,
            "timings_ms": {k: round(v * 1000, 2) for k, v in self.timings.items()},
            "tokens": self.tokens,
        }


class ResearchIQ:
    def __init__(
        self,
        settings: Settings | None = None,
        index: PaperIndex | None = None,
        llm: LLM | None = None,
        reranker: Reranker | None = None,
        answerer: Answerer | None = None,
        use_llm_from_settings: bool = True,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.index = index or PaperIndex(self.settings)
        if llm is None and answerer is None and use_llm_from_settings:
            llm = build_llm(self.settings)
        self.llm = llm
        self.answerer: Answerer = answerer or (
            LLMAnswerer(llm) if llm else ExtractiveAnswerer(idf=self.index.bm25.idf)
        )
        self.reranker = reranker or build_reranker(self.settings, self.index.bm25.idf)
        self.retriever = Retriever(self.index)
        self.checker = FaithfulnessChecker(self.settings.faithfulness_threshold, llm)

    # ------------------------------------------------------------------ library
    def add_pdf_bytes(self, filename: str, data: bytes) -> PaperRecord:
        return self.index.add_papers([load_paper_bytes(filename, data)])[0]

    def add_pdf(self, path: str | Path) -> PaperRecord:
        return self.index.add_papers([load_paper_path(path)])[0]

    def add_directory(self, directory: str | Path) -> list[PaperRecord]:
        return self.index.add_papers(load_papers_dir(directory))

    def titles(self) -> dict[str, str]:
        return {pid: rec.title for pid, rec in self.index.papers.items()}

    def new_memory(self) -> ConversationMemory:
        return ConversationMemory(self.settings.memory_turns)

    # ------------------------------------------------------------------ search
    def search(
        self, query: str, k: int = 8, mode: str = "hybrid", paper_ids: list[str] | None = None
    ) -> list[Retrieved]:
        """Semantic search: finds relevant passages even when the exact words are not present."""
        return self.retriever.retrieve(query, k, RetrievalParams(mode=mode), paper_ids)

    def evidence_coverage(self, question: str, retrieved: list[Retrieved], top_n: int = 3) -> float:
        q_terms = set(content_terms(question))
        if not q_terms or not retrieved:
            return 0.0
        found: set[str] = set()
        for r in retrieved[:top_n]:
            found |= set(content_terms(r.chunk.context_text))
        idf = self.index.bm25.idf
        total = sum(idf(t) for t in q_terms)
        return sum(idf(t) for t in q_terms & found) / total if total else 0.0

    # ------------------------------------------------------------------ question answering
    def retrieve_for(
        self,
        question: str,
        memory: ConversationMemory | None = None,
        cfg: AskConfig | None = None,
        paper_ids: list[str] | None = None,
    ) -> tuple[str, list[str], list[Retrieved], dict[str, float]]:
        cfg = cfg or AskConfig(top_k=self.settings.top_k)
        timings: dict[str, float] = {}
        t = time.perf_counter()
        titles = self.titles()
        standalone, scope = question, None
        if memory is not None and cfg.use_memory:
            standalone, scope = memory.resolve(question, titles)
        elif cfg.scope_by_mention:
            scope = mentioned_papers(question, titles) or None
        if not cfg.scope_by_mention and not (
            memory is not None and cfg.use_memory and memory.is_follow_up(question)
        ):
            scope = None
        if paper_ids:
            scope = list(paper_ids)  # an explicit selection from the caller always wins
        timings["resolve"] = time.perf_counter() - t

        t = time.perf_counter()
        params = RetrievalParams(mode=cfg.mode, fusion=cfg.fusion, candidate_k=cfg.candidate_k)
        pool = self.retriever.retrieve(standalone, cfg.candidate_k, params, scope)
        timings["retrieve"] = time.perf_counter() - t
        t = time.perf_counter()
        retrieved = self.reranker.rerank(standalone, pool, cfg.top_k) if cfg.rerank else pool[: cfg.top_k]
        timings["rerank"] = time.perf_counter() - t
        return standalone, scope or [], retrieved, timings

    def ask(
        self,
        question: str,
        memory: ConversationMemory | None = None,
        config: AskConfig | None = None,
        paper_ids: list[str] | None = None,
    ) -> AskResult:
        cfg = config or AskConfig(top_k=self.settings.top_k)
        started = time.perf_counter()
        if len(self.index) == 0:
            return AskResult(question, question, EMPTY_REPLY, abstained=True)
        standalone, scope, retrieved, timings = self.retrieve_for(question, memory, cfg, paper_ids)
        result = AskResult(question, standalone, "", retrieved=retrieved, scoped_to=scope, timings=timings)

        result.coverage = self.evidence_coverage(standalone, retrieved)
        if cfg.abstain and result.coverage < self.settings.abstain_coverage:
            result.answer, result.abstained = NO_ANSWER, True
            timings["total"] = time.perf_counter() - started
            return result

        blocks = [ContextBlock(i, r.chunk, r.chunk.text, r.score) for i, r in enumerate(retrieved, start=1)]
        t = time.perf_counter()
        history = memory.history() if memory is not None and cfg.use_memory else None
        generated = self.answerer.answer(question, blocks, history)
        text = generated.text
        if not isinstance(self.answerer, ExtractiveAnswerer):
            text = ensure_citations(text, blocks)
        text, citations = build_citations(text, blocks)
        timings["generate"] = time.perf_counter() - t
        result.model = generated.model
        result.contexts = blocks
        result.tokens = {
            "context": sum(count_tokens(b.text) for b in blocks),
            "input": generated.input_tokens,
            "output": generated.output_tokens or count_tokens(text),
        }

        if cfg.verify and text != NO_ANSWER:
            t = time.perf_counter()
            report = self.checker.check(text, blocks)
            result.faithfulness = report
            if cfg.strip_unsupported and report.unsupported:
                bad = {c.claim for c in report.unsupported}
                result.removed_claims = sorted(bad)
                text = (
                    " ".join(s for s in split_sentences(text) if strip_markers(s) not in bad).strip()
                    or NO_ANSWER
                )
                text, citations = build_citations(text, blocks)
            timings["verify"] = time.perf_counter() - t

        result.answer, result.citations = text, citations
        result.abstained = text == NO_ANSWER
        if memory is not None:
            cited = {c.chunk_id.rsplit("-", 1)[0] for c in citations}
            memory.add(question, text, sorted(cited))
        timings["total"] = time.perf_counter() - started
        return result

    # ------------------------------------------------------------------ paper-level features
    def _docs(self, paper_ids: list[str] | None):
        ids = paper_ids or list(self.index.documents)
        missing = [i for i in ids if i not in self.index.documents]
        if missing:
            raise KeyError(f"Unknown paper id(s): {', '.join(missing)}")
        return [self.index.documents[i] for i in ids]

    def summarize(self, paper_id: str) -> PaperSummary:
        return summarize_paper(self._docs([paper_id])[0], self.llm)

    def compare(self, paper_ids: list[str]) -> PaperComparison:
        return compare_papers(self._docs(paper_ids), self.llm)

    def research_gaps(self, paper_ids: list[str] | None = None) -> GapReport:
        return detect_gaps(self._docs(paper_ids), self.llm)
