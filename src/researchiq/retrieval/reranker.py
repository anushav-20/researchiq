from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import replace

from ..config import Settings
from ..schemas import Retrieved
from ..textutils import content_terms

log = logging.getLogger(__name__)


def _minmax(values: list[float]) -> list[float]:
    lo, hi = min(values), max(values)
    return [1.0] * len(values) if hi - lo < 1e-12 else [(v - lo) / (hi - lo) for v in values]


class Reranker(ABC):
    name = "reranker"

    @abstractmethod
    def score(self, query: str, passages: list[str]) -> list[float]:
        """One relevance score per passage (higher is better; scales differ between rerankers)."""

    def rerank(self, query: str, candidates: list[Retrieved], top_n: int) -> list[Retrieved]:
        if not candidates:
            return []
        scores = self.score(query, [c.chunk.context_text for c in candidates])
        ordered = sorted(zip(candidates, scores, strict=True), key=lambda pair: -pair[1])
        return [replace(c, score=float(s), source="rerank") for c, s in ordered[:top_n]]


class NoReranker(Reranker):
    name = "none"

    def score(self, query: str, passages: list[str]) -> list[float]:
        return [float(len(passages) - i) for i in range(len(passages))]

    def rerank(self, query: str, candidates: list[Retrieved], top_n: int) -> list[Retrieved]:
        return candidates[:top_n]


class CrossEncoderReranker(Reranker):
    """BGE reranker (a cross-encoder): reads the query and the passage together and scores the pair."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base") -> None:
        from sentence_transformers import CrossEncoder

        self.name = model_name
        self._model = CrossEncoder(model_name)

    def score(self, query: str, passages: list[str]) -> list[float]:
        return [
            float(s) for s in self._model.predict([(query, p) for p in passages], show_progress_bar=False)
        ]


class LexicalReranker(Reranker):
    """Dependency-free stand-in with the same interface as a cross-encoder.

    It also looks at query and passage *together* (unlike the independent scores from retrieval) but with
    hand-built features instead of a learned model:
      * idf-weighted coverage of the query terms,
      * coverage of consecutive query term pairs (phrase match),
      * proximity: how tightly the matched terms cluster in the passage.
    """

    name = "lexical"

    def __init__(self, idf: Callable[[str], float] | None = None, first_stage_weight: float = 0.5) -> None:
        self._idf = idf or (lambda term: 1.0)
        # Weight of the first-stage (hybrid) score in the final score. Pure lexical features (0.0) are noisy when
        # the query's key words are absent from every passage, which is exactly the paraphrase case.
        self.first_stage_weight = first_stage_weight

    def rerank(self, query: str, candidates: list[Retrieved], top_n: int) -> list[Retrieved]:
        if not candidates:
            return []
        lexical = _minmax(self.score(query, [c.chunk.context_text for c in candidates]))
        first = _minmax([c.score for c in candidates])
        w = self.first_stage_weight
        final = [(1 - w) * lx + w * fs for lx, fs in zip(lexical, first, strict=True)]
        ordered = sorted(zip(candidates, final, strict=True), key=lambda pair: -pair[1])
        return [replace(c, score=float(s), source="rerank") for c, s in ordered[:top_n]]

    def score(self, query: str, passages: list[str]) -> list[float]:
        q_terms = content_terms(query)
        if not q_terms:
            return [0.0] * len(passages)
        q_set = set(q_terms)
        total_idf = sum(self._idf(t) for t in q_set) or 1.0
        q_bigrams = set(zip(q_terms, q_terms[1:], strict=False))
        scores = []
        for passage in passages:
            p_terms = content_terms(passage)
            p_set = set(p_terms)
            matched = q_set & p_set
            if not matched:
                scores.append(0.0)
                continue
            coverage = sum(self._idf(t) for t in matched) / total_idf
            bigram = (
                (len(q_bigrams & set(zip(p_terms, p_terms[1:], strict=False))) / len(q_bigrams))
                if q_bigrams
                else 0.0
            )
            scores.append(0.55 * coverage + 0.25 * bigram + 0.20 * self._proximity(p_terms, matched))
        return scores

    @staticmethod
    def _proximity(p_terms: list[str], matched: set[str]) -> float:
        if len(matched) < 2:
            return 1.0 if matched else 0.0
        positions = [(i, t) for i, t in enumerate(p_terms) if t in matched]
        need, have, best, left = len(matched), {}, math.inf, 0
        for pos_r, term_r in positions:
            have[term_r] = have.get(term_r, 0) + 1
            while len(have) == need:
                best = min(best, pos_r - positions[left][0] + 1)
                term_l = positions[left][1]
                have[term_l] -= 1
                if have[term_l] == 0:
                    del have[term_l]
                left += 1
        return min(1.0, need / best) if best < math.inf else 0.0


def build_reranker(settings: Settings, idf: Callable[[str], float] | None = None) -> Reranker:
    backend = settings.reranker_backend.lower()
    if backend == "none":
        return NoReranker()
    if backend == "lexical":
        return LexicalReranker(idf)
    if backend in ("auto", "bge"):
        try:
            return CrossEncoderReranker(settings.reranker_model)
        except Exception as exc:
            if backend == "bge":
                raise
            log.warning(
                "Could not load %s (%s). Falling back to the lexical reranker; install the 'models' extra "
                "and allow access to huggingface.co for the BGE cross-encoder.",
                settings.reranker_model,
                exc.__class__.__name__,
            )
            return LexicalReranker(idf)
    raise ValueError(f"Unknown reranker backend '{settings.reranker_backend}'")
