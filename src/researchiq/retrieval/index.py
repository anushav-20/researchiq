from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

from ..chunking import PaperChunker, build_chunker
from ..config import Settings
from ..embeddings import Embedder, build_embedder
from ..schemas import Chunk, Document
from .bm25 import BM25Index
from .vector_store import ChromaStore


@dataclass
class PaperRecord:
    doc_id: str
    name: str
    title: str
    authors: str
    abstract: str
    n_sections: int
    n_chunks: int
    n_pages: int


class PaperIndex:
    """The searchable library: a chunk registry, a BM25 index and a ChromaDB collection kept in sync."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: Embedder | None = None,
        chunker: PaperChunker | None = None,
        store: ChromaStore | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.embedder = embedder or build_embedder(self.settings)
        self.chunker = chunker or build_chunker(self.settings)
        self.store = store or ChromaStore(self.settings.collection, self.settings.chroma_path)
        self.bm25 = BM25Index()
        self.chunks: list[Chunk] = []
        self.papers: dict[str, PaperRecord] = {}
        self.documents: dict[
            str, Document
        ] = {}  # parsed papers, kept for summaries, comparison and gap detection
        self._by_id: dict[str, Chunk] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ writes
    def add_papers(self, documents: list[Document]) -> list[PaperRecord]:
        with self._lock:
            records, fresh = [], []
            for document in documents:
                if document.doc_id in self.papers:
                    self._drop(document.doc_id)
                new_chunks = self.chunker.chunk(document)
                fresh.extend(new_chunks)
                self.chunks.extend(new_chunks)
                pages = max((s.page or 1 for s in document.sections), default=1)
                record = PaperRecord(
                    document.doc_id,
                    document.name,
                    document.title,
                    document.authors,
                    document.abstract,
                    len(document.sections),
                    len(new_chunks),
                    pages,
                )
                self.papers[document.doc_id] = record
                self.documents[document.doc_id] = document
                records.append(record)
            self._reindex(fresh)
            return records

    def remove_paper(self, doc_id: str) -> bool:
        with self._lock:
            if doc_id not in self.papers:
                return False
            self._drop(doc_id)
            self._reindex([])
            return True

    def _drop(self, doc_id: str) -> None:
        self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
        self.papers.pop(doc_id, None)
        self.documents.pop(doc_id, None)
        if not self.embedder.requires_fit:
            self.store.delete_document(doc_id)

    def _reindex(self, fresh: list[Chunk]) -> None:
        self._by_id = {c.chunk_id: c for c in self.chunks}
        texts = [c.context_text for c in self.chunks]
        self.bm25.build(texts)
        if not self.chunks:
            self.store.drop()
            return
        if self.embedder.requires_fit:
            self.embedder.fit(texts)
            self.store.recreate(self.embedder.dim)
            self.store.upsert(self.chunks, self.embedder.embed_documents(texts))
        else:
            self.store.ensure(self.embedder.dim)
            if fresh:
                self.store.upsert(fresh, self.embedder.embed_documents([c.context_text for c in fresh]))

    # ------------------------------------------------------------------ reads
    def search_vector(
        self, query: str, k: int, doc_ids: list[str] | None = None
    ) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        hits = self.store.search(self.embedder.embed_query(query), k, doc_ids)
        return [(self._by_id[cid], score) for cid, score in hits if cid in self._by_id]

    def search_bm25(self, query: str, k: int, doc_ids: list[str] | None = None) -> list[tuple[Chunk, float]]:
        ranked = self.bm25.search(query, len(self.chunks) if doc_ids else k)
        out = [(self.chunks[i], s) for i, s in ranked if not doc_ids or self.chunks[i].doc_id in doc_ids]
        return out[:k]

    def list_papers(self) -> list[PaperRecord]:
        return list(self.papers.values())

    def __len__(self) -> int:
        return len(self.chunks)

    # ------------------------------------------------------------------ persistence
    def save(self) -> None:
        path = Path(self.settings.data_dir)
        path.mkdir(parents=True, exist_ok=True)
        with (path / "library.jsonl").open("w", encoding="utf-8") as fh:
            for record in self.papers.values():
                fh.write(json.dumps({"kind": "paper", **asdict(record)}) + "\n")
            for chunk in self.chunks:
                fh.write(json.dumps({"kind": "chunk", **chunk.to_dict()}) + "\n")
            for doc in self.documents.values():
                fh.write(
                    json.dumps(
                        {
                            "kind": "doc",
                            "doc_id": doc.doc_id,
                            "name": doc.name,
                            "title": doc.title,
                            "authors": doc.authors,
                            "abstract": doc.abstract,
                            "sections": [asdict(s) for s in doc.sections],
                        }
                    )
                    + "\n"
                )

    def load(self) -> int:
        from ..schemas import Section

        registry = Path(self.settings.data_dir) / "library.jsonl"
        if not registry.exists():
            return 0
        with self._lock:
            self.chunks, self.papers, self.documents = [], {}, {}
            for line in registry.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                kind = row.pop("kind")
                if kind == "paper":
                    self.papers[row["doc_id"]] = PaperRecord(**row)
                elif kind == "chunk":
                    self.chunks.append(Chunk.from_dict(row))
                else:
                    self.documents[row["doc_id"]] = Document(
                        row["doc_id"],
                        row["name"],
                        "pdf",
                        [Section(**s) for s in row["sections"]],
                        row["title"],
                        row["authors"],
                        row["abstract"],
                    )
            persisted = self.store.count() == len(self.chunks) and not self.embedder.requires_fit
            self._reindex([] if persisted else list(self.chunks))
            return len(self.chunks)
