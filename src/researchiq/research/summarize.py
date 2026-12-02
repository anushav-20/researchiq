"""Structured paper summaries: problem, method, data, results, limitations, future work."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from ..generation.llm import LLM
from ..schemas import Document
from ..textutils import split_sentences

FIELDS = ("problem", "contribution", "method", "datasets", "results", "limitations", "future_work")
_NUMBER = re.compile(r"\d")
_RESULT_CUES = re.compile(
    r"\b(reach(?:es)?|achiev\w+|outperform\w*|improv\w+|lower\w*|reduc\w+|faster|accuracy|MSE|F1|recall|MRR)\b",
    re.I,
)


@dataclass
class Claim:
    text: str
    section: str
    page: int | None


@dataclass
class PaperSummary:
    doc_id: str
    title: str
    authors: str
    fields: dict[str, list[Claim]] = field(default_factory=dict)
    method: str = "extractive"  # extractive | llm

    def to_dict(self) -> dict[str, object]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "authors": self.authors,
            "method": self.method,
            "fields": {
                k: [{"text": c.text, "section": c.section, "page": c.page} for c in v]
                for k, v in self.fields.items()
            },
        }

    def to_markdown(self) -> str:
        names = {
            "problem": "Problem",
            "contribution": "Contribution",
            "method": "Method",
            "datasets": "Data and setup",
            "results": "Results",
            "limitations": "Limitations",
            "future_work": "Future work",
        }
        lines = [f"## {self.title}", f"*{self.authors}*" if self.authors else ""]
        for key in FIELDS:
            claims = self.fields.get(key) or []
            if claims:
                lines += [f"\n**{names[key]}**"] + [
                    f"- {c.text} (p. {c.page})" if c.page else f"- {c.text}" for c in claims
                ]
        return "\n".join(x for x in lines if x is not None)


def _section(doc: Document, *names: str):
    for s in doc.sections:
        if any(n in s.heading.lower() for n in names):
            yield s


def _claims(doc: Document, names: tuple[str, ...], keep=lambda s: True, limit: int = 3) -> list[Claim]:
    out = []
    for sec in _section(doc, *names):
        for sentence in split_sentences(sec.text):
            if keep(sentence):
                out.append(Claim(sentence, sec.heading, sec.page))
    return out[:limit]


def heuristic_summary(doc: Document) -> PaperSummary:
    """Pick sentences from the right sections by cue words. Every claim is copied from the paper with its page."""
    problem = _claims(
        doc,
        ("abstract", "introduction"),
        lambda s: bool(
            re.search(
                r"\b(limited|struggle|assum\w+|difficult|expensive|poor\w*|hard|challeng\w+|degrades)\b",
                s,
                re.I,
            )
        ),
        2,
    )
    contribution = _claims(
        doc,
        ("abstract",),
        lambda s: bool(re.search(r"\b(we (propose|present|introduce|ask)|is a|introduce)\b", s, re.I)),
        2,
    )
    fields = {
        "problem": problem or _claims(doc, ("introduction",), limit=1),
        "contribution": contribution,
        "method": _claims(doc, ("method", "approach"), limit=3),
        "datasets": _claims(
            doc,
            ("experiment",),
            lambda s: bool(
                re.search(r"\b(evaluat\w+|dataset|benchmark|compare|baseline|seeds|runs)\b", s, re.I)
            ),
            3,
        ),
        "results": _claims(
            doc, ("result",), lambda s: bool(_NUMBER.search(s)) and bool(_RESULT_CUES.search(s)), 4
        ),
        "limitations": _claims(doc, ("limitation",), limit=3),
        "future_work": _claims(doc, ("conclusion", "future"), lambda s: "future work" in s.lower(), 2),
    }
    return PaperSummary(doc.doc_id, doc.title, doc.authors, fields, "extractive")


def summarize_paper(doc: Document, llm: LLM | None = None) -> PaperSummary:
    """LLM summary if a model is configured (falls back to the extractive one on any failure)."""
    base = heuristic_summary(doc)
    if llm is None:
        return base
    text = "\n\n".join(f"[{s.heading}, p.{s.page}] {s.text}" for s in doc.sections)[:9000]
    prompt = (
        "Summarise this research paper. Use only the text. Reply with JSON only, using these keys, each a list of "
        'short strings: "problem", "contribution", "method", "datasets", "results", "limitations", "future_work". '
        f"Keep numbers exactly as written.\n\nPaper: {doc.title}\n\n{text}"
    )
    try:
        reply = llm.generate("You summarise research papers faithfully.", prompt, max_tokens=900).text
        data = json.loads(re.search(r"\{.*\}", reply, re.S).group(0))
        fields = {k: [Claim(str(t), "", None) for t in data.get(k, [])][:4] for k in FIELDS}
        if not any(fields.values()):
            return base
        return PaperSummary(doc.doc_id, doc.title, doc.authors, fields, "llm")
    except Exception:
        return base
