from __future__ import annotations

import hashlib
import math
from collections import Counter

import numpy as np

from ..textutils import content_terms
from .base import Embedder, l2_normalize


class HashingEmbedder(Embedder):
    """Feature-hashing bag of words and bigrams. Deterministic, needs no fitting or model download.

    It captures lexical overlap only, so it is used for tests and as the topic-shift signal for semantic
    chunking when no pretrained model is available. It is not a semantic embedding model.
    """

    name = "hashing"

    def __init__(self, dim: int = 512) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.md5(feature.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "little") % self._dim
        sign = 1.0 if digest[4] & 1 else -1.0
        return index, sign

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            terms = content_terms(text)
            features = Counter(terms) + Counter(f"{a}_{b}" for a, b in zip(terms, terms[1:], strict=False))
            for feature, count in features.items():
                index, sign = self._bucket(feature)
                matrix[row, index] += sign * (1.0 + math.log(count))
        return l2_normalize(matrix)
