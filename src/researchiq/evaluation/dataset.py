from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class QAItem:
    id: str
    type: str
    question: str
    evidence: list[str] = field(default_factory=list)
    reference_answer: str = ""
    history: list[tuple[str, str]] = field(default_factory=list)

    @property
    def answerable(self) -> bool:
        return bool(self.evidence)


def load_qa(path: str | Path) -> list[QAItem]:
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            items.append(
                QAItem(
                    row["id"],
                    row["type"],
                    row["question"],
                    row.get("evidence", []),
                    row.get("reference_answer", ""),
                    [tuple(t) for t in row.get("history", [])],
                )
            )
    return items


def _norm(text: str) -> str:
    """Lower-case and collapse punctuation/whitespace, so PDF extraction quirks don't break matching."""
    return " " + re.sub(r"[^a-z0-9]+", " ", text.lower()).strip() + " "


def chunk_contains(chunk_text: str, evidence_sentence: str) -> bool:
    """A chunk is relevant to an evidence sentence only if it contains the whole sentence."""
    return _norm(evidence_sentence) in _norm(chunk_text)
