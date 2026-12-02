from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..config import Settings
from ..schemas import Chunk, Document


class PaperChunker:
    """Section-aware chunking with LangChain's ``RecursiveCharacterTextSplitter``.

    Each section is split on its own, so a chunk never crosses a heading and keeps one section and one page
    for its citation. Paragraph and sentence boundaries are preferred over arbitrary cuts. A chunk's
    ``doc_name`` is the paper title, which is what citations show.
    """

    def __init__(self, chunk_chars: int = 700, overlap_chars: int = 100) -> None:
        self.chunk_chars, self.overlap_chars = chunk_chars, overlap_chars
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_chars,
            chunk_overlap=overlap_chars,
            separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
        )

    def chunk(self, document: Document) -> list[Chunk]:
        chunks: list[Chunk] = []
        for section in document.sections:
            for piece in self._splitter.split_text(section.text):
                text = piece.strip()
                if text:
                    chunks.append(
                        Chunk(
                            f"{document.doc_id}-{len(chunks):03d}",
                            document.doc_id,
                            document.title or document.name,
                            text,
                            section.heading,
                            section.page,
                            len(chunks),
                        )
                    )
        return chunks


def build_chunker(settings: Settings, chunk_chars: int | None = None) -> PaperChunker:
    return PaperChunker(chunk_chars or settings.chunk_chars, settings.chunk_overlap_chars)
