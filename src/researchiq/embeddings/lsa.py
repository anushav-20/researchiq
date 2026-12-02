from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from ..textutils import content_terms
from .base import Embedder, l2_normalize


def _analyze(doc: str) -> list[str]:
    terms = content_terms(doc)
    return terms + [f"{a}_{b}" for a, b in zip(terms, terms[1:], strict=False)]


class LSAEmbedder(Embedder):
    """TF-IDF followed by truncated SVD (latent semantic analysis).

    A real dense embedding that runs offline, so the whole system works with no model download. Unlike BGE
    it only learns relationships between words that co-occur in *your* corpus, so it is weaker on paraphrases.
    It is fitted on the indexed chunks, which is why :attr:`requires_fit` is true.
    """

    name = "lsa"
    requires_fit = True

    def __init__(self, n_components: int = 96, seed: int = 7) -> None:
        self._target = n_components
        self._seed = seed
        self._vectorizer: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None
        self._dim = n_components

    @property
    def dim(self) -> int:
        return self._dim

    def fit(self, texts: list[str]) -> None:
        self._vectorizer = TfidfVectorizer(analyzer=_analyze, sublinear_tf=True)
        tfidf = self._vectorizer.fit_transform(texts)
        components = max(2, min(self._target, tfidf.shape[0] - 1, tfidf.shape[1] - 1))
        self._svd = TruncatedSVD(n_components=components, random_state=self._seed)
        self._svd.fit(tfidf)
        self._dim = components

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if self._vectorizer is None or self._svd is None:
            raise RuntimeError("LSAEmbedder must be fitted before use")
        return l2_normalize(self._svd.transform(self._vectorizer.transform(texts)))
