from __future__ import annotations

import math
from collections import Counter, defaultdict

from ..textutils import content_terms


class BM25Index:
    """Okapi BM25 over pre-tokenised documents (no external dependency, easy to inspect and test)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._postings: dict[str, dict[int, int]] = defaultdict(dict)
        self._doc_len: list[int] = []
        self._avg_len = 0.0
        self.n_docs = 0

    def build(self, texts: list[str]) -> None:
        self._postings = defaultdict(dict)
        self._doc_len = []
        for doc_id, text in enumerate(texts):
            terms = content_terms(text)
            self._doc_len.append(len(terms))
            for term, tf in Counter(terms).items():
                self._postings[term][doc_id] = tf
        self.n_docs = len(texts)
        self._avg_len = (sum(self._doc_len) / self.n_docs) if self.n_docs else 0.0

    def idf(self, term: str) -> float:
        """BM25 idf. Terms never seen in the corpus get the maximum idf, so unknown words are treated as rare."""
        df = len(self._postings.get(term, ()))
        return math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> dict[int, float]:
        result: dict[int, float] = defaultdict(float)
        for term in set(content_terms(query)):
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self.idf(term)
            for doc_id, tf in postings.items():
                norm = 1.0 - self.b + self.b * self._doc_len[doc_id] / (self._avg_len or 1.0)
                result[doc_id] += idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)
        return result

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        ranked = sorted(self.scores(query).items(), key=lambda item: (-item[1], item[0]))
        return ranked[:k]
