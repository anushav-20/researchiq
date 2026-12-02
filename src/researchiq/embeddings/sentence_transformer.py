from __future__ import annotations

import numpy as np

from .base import Embedder, l2_normalize

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class SentenceTransformerEmbedder(Embedder):
    """BGE (or any Sentence Transformers model). Imported lazily: the ``models`` extra is optional."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self._model = SentenceTransformer(model_name)
        self._dim = int(self._model.get_sentence_embedding_dimension())
        self._is_bge = "bge" in model_name.lower()

    @property
    def dim(self) -> int:
        return self._dim

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return l2_normalize(np.asarray(vectors, dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        query = f"{BGE_QUERY_INSTRUCTION}{text}" if self._is_bge else text
        return self.embed_documents([query])[0]
