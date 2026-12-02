"""Side-by-side paper comparison: methodology, datasets, baselines, metrics and head-to-head results."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..generation.llm import LLM
from ..schemas import Document
from ..textutils import split_sentences
from .memory import short_name
from .summarize import PaperSummary, summarize_paper

_METRIC = re.compile(
    r"\b(?P<metric>MSE|MAE|F1|accuracy|Recall@\d+|MRR|BLEU|AUC)\b\s+(?:of\s+|to\s+|reaches\s+|is\s+)?(?P<value>\d+(?:\.\d+)?%?)",
    re.I,
)
_NOT_DATASETS = {
    "We",
    "On",
    "The",
    "All",
    "Each",
    "It",
    "Baselines",
    "Experiments",
    "Informer",
    "Autoformer",
    "DLinear",
    "BioBERT",
    "ClinicalBERT",
    "FedAvg",
    "Clustered",
    "FL",
    "SparseTide",
    "LagMixer",
    "RetroCite",
    "FedDrift",
}
_STRIP_AT = re.compile(r"\s(?:which|with|that|where|and compare)\b|,\sa\s|\.", re.I)


@dataclass
class Metric:
    name: str
    value: str
    dataset: str
    sentence: str
    page: int | None


@dataclass
class PaperFacts:
    doc_id: str
    title: str
    name: str
    methodology: list[str]
    datasets: list[str]
    baselines: list[str]
    metrics: list[Metric]
    limitations: list[str]


@dataclass
class PaperComparison:
    papers: list[PaperFacts]
    shared_datasets: list[str]
    head_to_head: list[dict[str, str]] = field(default_factory=list)
    narrative: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "papers": [
                {
                    "doc_id": p.doc_id,
                    "title": p.title,
                    "name": p.name,
                    "methodology": p.methodology,
                    "datasets": p.datasets,
                    "baselines": p.baselines,
                    "limitations": p.limitations,
                    "metrics": [m.__dict__ for m in p.metrics],
                }
                for p in self.papers
            ],
            "shared_datasets": self.shared_datasets,
            "head_to_head": self.head_to_head,
            "narrative": self.narrative,
        }

    def to_markdown(self) -> str:
        head = "| | " + " | ".join(p.name for p in self.papers) + " |"
        rows = [head, "|---|" + "---|" * len(self.papers)]
        for label, getter in (
            ("Methodology", lambda p: " ".join(p.methodology[:2])),
            ("Datasets", lambda p: ", ".join(p.datasets)),
            ("Baselines", lambda p: ", ".join(p.baselines)),
            (
                "Key results",
                lambda p: "; ".join(
                    f"{m.name} {m.value}" + (f" on {m.dataset}" if m.dataset else "") for m in p.metrics[:3]
                ),
            ),
            ("Limitations", lambda p: " ".join(p.limitations[:1])),
        ):
            rows.append(
                f"| **{label}** | "
                + " | ".join(getter(p).replace("|", "/") or "-" for p in self.papers)
                + " |"
            )
        out = "\n".join(rows)
        if self.head_to_head:
            out += "\n\n**Head to head on shared datasets**\n" + "\n".join(
                f"- {h['dataset']} ({h['metric']}): "
                + ", ".join(f"{k} {v}" for k, v in h.items() if k not in ("dataset", "metric"))
                for h in self.head_to_head
            )
        return out + (f"\n\n{self.narrative}" if self.narrative else "")


def extract_datasets(doc: Document) -> list[str]:
    """Dataset names from 'We evaluate on X, Y and Z' sentences in the experiments section (heuristic)."""
    names: list[str] = []
    for sec in doc.sections:
        if "experiment" not in sec.heading.lower():
            continue
        for sentence in split_sentences(sec.text):
            match = re.search(r"evaluate on (.+)", sentence)
            if not match:
                continue
            segment = match.group(1)
            # keep names up to descriptive clauses, but names after "and" still count
            for part in re.split(r",\s+(?:a|an)\s+[^,]*?(?=,|\sand\s|$)|\swhich\s[^,.]*", segment):
                for token in re.findall(r"[A-Z][A-Za-z0-9\-]*|[a-z]\d[A-Za-z0-9\-]*", part):
                    if token not in _NOT_DATASETS and token not in names:
                        names.append(token)
    return names


def extract_metrics(doc: Document, datasets: list[str]) -> list[Metric]:
    """First 'metric ... value' in each results sentence is taken as this paper's own number (heuristic)."""
    out = []
    for sec in doc.sections:
        if "result" not in sec.heading.lower():
            continue
        for sentence in split_sentences(sec.text):
            match = _METRIC.search(sentence)
            if match:
                ds = next((d for d in datasets if d.lower() in sentence.lower()), "")
                out.append(
                    Metric(
                        match.group("metric").upper()
                        if match.group("metric").lower() in ("mse", "mae", "f1", "mrr", "bleu", "auc")
                        else match.group("metric").lower(),
                        match.group("value"),
                        ds,
                        sentence,
                        sec.page,
                    )
                )
    return out


def facts_for(doc: Document, summary: PaperSummary) -> PaperFacts:
    datasets = extract_datasets(doc)
    baselines: list[str] = []
    for sec in doc.sections:
        for sentence in split_sentences(sec.text):
            m = re.search(
                r"(?:compare against|compare with|Baselines are)\s+(.+?)(?:\s+using|\.|$)", sentence
            )
            if m:
                baselines += [b for b in re.split(r",\s*|\s+and\s+", m.group(1)) if b and b not in baselines]
    return PaperFacts(
        doc.doc_id,
        doc.title,
        short_name(doc.title),
        [c.text for c in summary.fields.get("method", [])],
        datasets,
        baselines,
        extract_metrics(doc, datasets),
        [c.text for c in summary.fields.get("limitations", [])],
    )


def compare_papers(docs: list[Document], llm: LLM | None = None) -> PaperComparison:
    if len(docs) < 2:
        raise ValueError("Select at least two papers to compare")
    facts = [facts_for(d, summarize_paper(d)) for d in docs]
    shared = [d for d in facts[0].datasets if all(d in f.datasets for f in facts[1:])]
    head = []
    for dataset in shared:
        by_metric: dict[str, dict[str, str]] = {}
        for f in facts:
            for m in f.metrics:
                if m.dataset == dataset:
                    by_metric.setdefault(m.name, {}).setdefault(f.name, m.value)
        for metric, values in by_metric.items():
            if len(values) == len(facts):
                head.append({"dataset": dataset, "metric": metric, **values})
    comparison = PaperComparison(facts, shared, head)
    if llm is not None:
        try:
            comparison.narrative = llm.generate(
                "You compare research papers using only the provided facts.",
                "Write 3 to 5 sentences comparing these papers' methods, data and results. Use only these facts and quote "
                f"numbers exactly.\n\n{comparison.to_markdown()}",
                max_tokens=400,
            ).text.strip()
        except Exception:
            comparison.narrative = ""
    return comparison
