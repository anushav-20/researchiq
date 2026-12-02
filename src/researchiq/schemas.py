"""Plain data containers passed between pipeline stages."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Section:
    heading: str
    text: str
    page: int | None = None


@dataclass
class Document:
    doc_id: str
    name: str
    source_type: str
    sections: list[Section]
    title: str = ""
    authors: str = ""
    abstract: str = ""

    @property
    def text(self) -> str:
        return "\n\n".join(s.text for s in self.sections)

    @staticmethod
    def make_id(data: bytes) -> str:
        return hashlib.sha1(data).hexdigest()[:12]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_name: str
    text: str
    section: str = ""
    page: int | None = None
    index: int = 0

    @property
    def context_text(self) -> str:
        """Text used for indexing: the chunk prefixed with its document and section (contextual chunking)."""
        prefix = " | ".join(p for p in (self.doc_name, self.section) if p)
        return f"{prefix}: {self.text}" if prefix else self.text

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        return cls(**data)


@dataclass
class Retrieved:
    chunk: Chunk
    score: float
    source: str = "hybrid"  # vector | bm25 | hybrid | rerank
    ranks: dict[str, int] = field(default_factory=dict)

    def brief(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc": self.chunk.doc_name,
            "section": self.chunk.section,
            "page": self.chunk.page,
            "score": round(float(self.score), 4),
            "source": self.source,
        }


@dataclass
class ContextBlock:
    """One numbered passage handed to the generator. ``text`` may be a compressed version of the chunk."""

    n: int
    chunk: Chunk
    text: str
    score: float = 0.0
