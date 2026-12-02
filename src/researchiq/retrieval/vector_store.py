from __future__ import annotations

import contextlib
import uuid

import chromadb
import numpy as np

from ..schemas import Chunk


class ChromaStore:
    """Thin wrapper over a ChromaDB collection (cosine space). Persistent if ``path`` is given, else in memory."""

    def __init__(self, collection: str = "researchiq", path: str = "") -> None:
        self.collection_name = collection
        self._path = path
        if path:
            self.client = chromadb.PersistentClient(path=path)
        else:
            self.client = chromadb.EphemeralClient()
            # Ephemeral clients share one in-process system, so isolate each store with a unique collection.
            self.collection_name = f"{collection}-{uuid.uuid4().hex[:8]}"
        self._col = None

    @property
    def collection(self):
        if self._col is None:
            self._col = self.client.get_or_create_collection(
                self.collection_name, metadata={"hnsw:space": "cosine"}
            )
        return self._col

    def recreate(self, dim: int | None = None) -> None:
        with contextlib.suppress(Exception):  # the collection may not exist yet
            self.client.delete_collection(self.collection_name)
        self._col = None
        _ = self.collection

    def ensure(self, dim: int | None = None) -> None:
        _ = self.collection

    def drop(self) -> None:
        self.recreate()

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        for start in range(0, len(chunks), 256):
            part = chunks[start : start + 256]
            self.collection.upsert(
                ids=[c.chunk_id for c in part],
                embeddings=vectors[start : start + 256].tolist(),
                documents=[c.text for c in part],
                metadatas=[
                    {"doc_id": c.doc_id, "doc_name": c.doc_name, "section": c.section, "page": c.page or 0}
                    for c in part
                ],
            )

    def delete_document(self, doc_id: str) -> None:
        self.collection.delete(where={"doc_id": doc_id})

    def search(self, vector: np.ndarray, k: int, doc_ids: list[str] | None = None) -> list[tuple[str, float]]:
        total = self.collection.count()
        if total == 0:
            return []
        where = {"doc_id": {"$in": doc_ids}} if doc_ids else None
        result = self.collection.query(
            query_embeddings=[vector.tolist()], n_results=min(k, total), where=where
        )
        return [
            (cid, 1.0 - float(dist))
            for cid, dist in zip(result["ids"][0], result["distances"][0], strict=True)
        ]

    def count(self) -> int:
        return int(self.collection.count())
