"""Research-gap detection: recurring limitations and future-work items across papers."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..generation.llm import LLM
from ..schemas import Document
from ..textutils import content_terms, split_sentences
from .memory import short_name

# theme -> cue terms (stemmed on use). Editable: pass your own dict to detect_gaps().
DEFAULT_THEMES: dict[str, tuple[str, ...]] = {
    "Generalisation beyond the training domain": (
        "single",
        "only",
        "transfer",
        "generalise",
        "generalize",
        "other fields",
        "other institutions",
        "languages",
        "biomedical",
    ),
    "Scale and high-dimensional data": (
        "variables",
        "high-dimensional",
        "dimensional",
        "more than",
        "large",
        "scale",
    ),
    "Real-world deployment": (
        "simulated",
        "real deployment",
        "real devices",
        "deployment",
        "real-world",
        "irregularly",
    ),
    "Restrictive assumptions": ("assumes", "assumption", "stable", "fixed", "requires", "needs"),
    "Privacy and information leakage": ("privacy", "leaks", "private", "information about"),
    "Cost, latency and efficiency": ("latency", "cost", "communication", "memory", "slower"),
    "Richer model components": ("attention", "graph features", "jointly", "learning the", "citation graph"),
}


@dataclass
class GapEvidence:
    paper: str
    doc_id: str
    sentence: str
    kind: str  # limitation | future_work
    page: int | None


@dataclass
class Theme:
    name: str
    evidence: list[GapEvidence] = field(default_factory=list)

    @property
    def papers(self) -> list[str]:
        return sorted({e.paper for e in self.evidence})


@dataclass
class GapReport:
    themes: list[Theme]
    unclassified: list[GapEvidence]
    directions: str = ""
    method: str = "lexicon"

    def to_dict(self) -> dict[str, object]:
        ev = lambda e: {"paper": e.paper, "sentence": e.sentence, "kind": e.kind, "page": e.page}  # noqa: E731
        return {
            "method": self.method,
            "directions": self.directions,
            "themes": [
                {"name": t.name, "papers": t.papers, "evidence": [ev(e) for e in t.evidence]}
                for t in self.themes
            ],
            "unclassified": [ev(e) for e in self.unclassified],
        }

    def to_markdown(self) -> str:
        out = []
        for t in self.themes:
            out.append(
                f"### {t.name}  ({len(t.papers)} paper{'s' if len(t.papers) != 1 else ''}: {', '.join(t.papers)})"
            )
            out += [f"- {e.paper}: {e.sentence}" for e in t.evidence]
        if self.directions:
            out += ["", "### Suggested directions", self.directions]
        return "\n".join(out)


def collect_evidence(docs: list[Document]) -> list[GapEvidence]:
    found = []
    for doc in docs:
        name = short_name(doc.title)
        for sec in doc.sections:
            heading = sec.heading.lower()
            if "limitation" in heading:
                found += [
                    GapEvidence(name, doc.doc_id, s, "limitation", sec.page)
                    for s in split_sentences(sec.text)
                ]
            elif "future" in heading or "conclusion" in heading:
                found += [
                    GapEvidence(name, doc.doc_id, s, "future_work", sec.page)
                    for s in split_sentences(sec.text)
                    if re.search(r"\bfuture work\b|\bwe plan\b", s, re.I)
                ]
    return found


def detect_gaps(
    docs: list[Document], llm: LLM | None = None, themes: dict[str, tuple[str, ...]] | None = None
) -> GapReport:
    """Group limitation and future-work sentences into themes; themes shared by several papers are the stronger gaps."""
    themes = DEFAULT_THEMES if themes is None else themes
    buckets = {name: Theme(name) for name in themes}
    unclassified = []
    for ev in collect_evidence(docs):
        lowered = ev.sentence.lower()
        stems = set(content_terms(ev.sentence))
        matched = [
            name
            for name, cues in themes.items()
            if any((c in lowered) if " " in c else (c in lowered.split() or c in stems) for c in cues)
        ]
        if not matched:
            unclassified.append(ev)
        for name in matched:
            buckets[name].evidence.append(ev)
    ranked = sorted(
        (t for t in buckets.values() if t.evidence), key=lambda t: (-len(t.papers), -len(t.evidence), t.name)
    )
    report = GapReport(ranked, unclassified)
    if llm is not None and ranked:
        try:
            prompt = (
                "Below are limitations and future-work statements from several papers, grouped into themes. Suggest 3 concrete research "
                "directions. Base each on the statements, name the papers, and do not invent results.\n\n"
                + report.to_markdown()
            )
            report.directions = llm.generate(
                "You identify research gaps from stated limitations.", prompt, max_tokens=500
            ).text.strip()
            report.method = "lexicon+llm"
        except Exception:
            pass
    return report
