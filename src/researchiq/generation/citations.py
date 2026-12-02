"""Citation handling: map ``[n]`` markers in an answer back to documents, sections and pages."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..schemas import ContextBlock
from ..textutils import split_sentences
from ..verification.faithfulness import strip_markers, support_score

_MARKER = re.compile(r"\[(\d+)\]")


@dataclass
class Citation:
    n: int
    doc: str
    section: str
    page: int | None
    chunk_id: str
    snippet: str

    def to_dict(self) -> dict[str, object]:
        return {
            "n": self.n,
            "doc": self.doc,
            "section": self.section,
            "page": self.page,
            "chunk_id": self.chunk_id,
            "snippet": self.snippet,
        }


def build_citations(answer: str, blocks: list[ContextBlock]) -> tuple[str, list[Citation]]:
    """Keep only markers that point at a real context block (a model can invent ``[7]``) and describe each one."""
    by_n = {b.n: b for b in blocks}
    cited: list[int] = []

    def keep(match: re.Match[str]) -> str:
        n = int(match.group(1))
        if n not in by_n:
            return ""
        if n not in cited:
            cited.append(n)
        return match.group(0)

    cleaned = re.sub(r"\s{2,}", " ", _MARKER.sub(keep, answer)).strip()
    citations = [
        Citation(
            n,
            by_n[n].chunk.doc_name,
            by_n[n].chunk.section,
            by_n[n].chunk.page,
            by_n[n].chunk.chunk_id,
            by_n[n].text[:240],
        )
        for n in sorted(cited)
    ]
    return cleaned, citations


def ensure_citations(answer: str, blocks: list[ContextBlock], min_support: float = 0.5) -> str:
    """Add a marker to every sentence that has none, using the best-supporting block. Sentences with no support stay bare."""
    out = []
    for sentence in split_sentences(answer):
        if _MARKER.search(sentence):
            out.append(sentence)
            continue
        scored = [(support_score(strip_markers(sentence), b.text), b.n) for b in blocks]
        score, n = max(scored, default=(0.0, 0))
        out.append(f"{sentence} [{n}]" if score >= min_support and n else sentence)
    return " ".join(out)
