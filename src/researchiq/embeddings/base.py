from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Embedder(ABC):
    """Turns text into L2-normalised vectors, so cosine similarity is a dot product."""

    name: str = "embedder"
    #: True when the embedder must see the corpus before it can embed (LSA). The index then refits it on every change.
    requires_fit: bool = False

    @property
    @abstractmethod
    def dim(self) -> int: ...

    def fit(self, texts: list[str]) -> None:  # noqa: B027 - optional hook
        """Learn corpus statistics. A no-op for pretrained models."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)
