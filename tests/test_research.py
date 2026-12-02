import pytest

from researchiq.ingestion import load_paper_path
from researchiq.research import (
    ConversationMemory,
    compare_papers,
    detect_gaps,
    extract_datasets,
    extract_metrics,
    mentioned_papers,
    summarize_paper,
)
from researchiq.research.compare import PaperComparison

TITLES = {
    "a": "SparseTide: Period-Aware Sparse Attention",
    "b": "LagMixer: An All-MLP Baseline",
    "c": "RetroCite: Retrieval",
}


@pytest.fixture(scope="module")
def docs(papers_dir):
    return {p.stem: load_paper_path(p) for p in papers_dir.glob("*.pdf")}


# ----------------------------------------------------------------------------- memory
def test_mentioned_papers_matches_short_names():
    assert mentioned_papers("How does sparsetide compare with LagMixer?", TITLES) == ["a", "b"]
    assert mentioned_papers("Which paper is fastest?", TITLES) == []


def test_follow_up_detection_and_resolution():
    m = ConversationMemory()
    assert not m.is_follow_up("What dataset does it use?")  # nothing to follow up on yet
    m.add("How is the period estimated in SparseTide?", "With an FFT.", ["a"])
    assert m.is_follow_up("What dataset does it use?") and m.is_follow_up("and the limitations?")
    assert not m.is_follow_up("Which paper uses reinforcement learning?")
    standalone, scope = m.resolve("What dataset does it use?", TITLES)
    assert "How is the period estimated" in standalone and scope == ["a"]
    assert m.resolve("What does LagMixer train on?", TITLES) == ("What does LagMixer train on?", ["b"])
    assert m.resolve("Which paper uses reinforcement learning?", TITLES) == (
        "Which paper uses reinforcement learning?",
        None,
    )


def test_memory_window_and_clear():
    m = ConversationMemory(max_turns=2)
    for i in range(4):
        m.add(f"q{i}", f"a{i}")
    assert [q for q, _ in m.history()] == ["q2", "q3"]
    m.clear()
    assert m.history() == []


# ----------------------------------------------------------------------------- summaries
def test_summary_fields_come_from_the_right_sections_with_pages(docs):
    s = summarize_paper(docs["sparsetide"])
    assert s.method == "extractive"
    assert any("quadratic cost" in c.text for c in s.fields["problem"])
    assert any("dominant period" in c.text for c in s.fields["method"]) and s.fields["method"][0].page == 2
    assert any("MSE of 0.412" in c.text for c in s.fields["results"])
    assert s.fields["limitations"][0].section == "Limitations" and s.fields["limitations"][0].page == 3
    assert any("Future work" in c.text for c in s.fields["future_work"])
    md = s.to_markdown()
    assert "**Results**" in md and "(p. 2)" in md and s.to_dict()["fields"]["datasets"]


class JSONLLM:
    name = "fake"

    def __init__(self, reply):
        self.reply = reply

    def generate(self, system, prompt, max_tokens=600, temperature=0.0):
        from researchiq.generation import LLMResponse

        if isinstance(self.reply, Exception):
            raise self.reply
        return LLMResponse(self.reply)


def test_llm_summary_and_fallback(docs):
    llm = JSONLLM('{"problem": ["Attention is costly."], "method": ["FFT lags."], "results": ["MSE 0.412"]}')
    s = summarize_paper(docs["sparsetide"], llm)
    assert s.method == "llm" and s.fields["problem"][0].text == "Attention is costly."
    for bad in ("not json", RuntimeError("down"), "{}"):
        assert summarize_paper(docs["sparsetide"], JSONLLM(bad)).method == "extractive"


# ----------------------------------------------------------------------------- comparison
@pytest.mark.parametrize(
    ("slug", "expected"),
    [
        ("sparsetide", ["ETTh1", "Weather"]),
        ("lagmixer", ["ETTh1", "Weather", "Electricity", "Traffic"]),
        ("retrocite", ["S2Cite", "ACL-ARC"]),
        ("clinnote_bert", ["i2b2-2010", "MedNLI"]),
        ("feddrift", ["FEMNIST", "CIFAR-10"]),
    ],
)
def test_dataset_extraction(docs, slug, expected):
    assert extract_datasets(docs[slug]) == expected


def test_metric_extraction_takes_the_papers_own_number(docs):
    ds = extract_datasets(docs["lagmixer"])
    metrics = {(m.dataset, m.name): m.value for m in extract_metrics(docs["lagmixer"], ds)}
    assert metrics[("ETTh1", "MSE")] == "0.425"  # not SparseTide's 0.412 that the sentence also mentions
    fed = {
        (m.dataset, m.name): m.value
        for m in extract_metrics(docs["feddrift"], extract_datasets(docs["feddrift"]))
    }
    assert fed[("FEMNIST", "accuracy")] == "78.4%"


def test_compare_two_papers_finds_shared_datasets_and_head_to_head(docs):
    comparison = compare_papers([docs["sparsetide"], docs["lagmixer"]])
    assert comparison.shared_datasets == ["ETTh1", "Weather"]
    h2h = {(h["dataset"], h["metric"]): h for h in comparison.head_to_head}
    assert h2h[("ETTh1", "MSE")]["SparseTide"] == "0.412" and h2h[("ETTh1", "MSE")]["LagMixer"] == "0.425"
    names = [p.name for p in comparison.papers]
    assert names == ["SparseTide", "LagMixer"] and "SparseTide" in comparison.papers[1].baselines
    md = comparison.to_markdown()
    assert "| **Datasets** |" in md and "Head to head" in md and isinstance(comparison, PaperComparison)


def test_compare_papers_without_overlap_and_validation(docs):
    comparison = compare_papers([docs["sparsetide"], docs["clinnote_bert"]])
    assert comparison.shared_datasets == [] and comparison.head_to_head == []
    with pytest.raises(ValueError):
        compare_papers([docs["sparsetide"]])


def test_compare_narrative_from_llm(docs):
    c = compare_papers([docs["sparsetide"], docs["lagmixer"]], JSONLLM("SparseTide edges LagMixer on ETTh1."))
    assert (
        c.narrative.startswith("SparseTide edges")
        and compare_papers([docs["sparsetide"], docs["lagmixer"]], JSONLLM(RuntimeError("x"))).narrative == ""
    )


# ----------------------------------------------------------------------------- gaps
def test_gap_themes_group_papers(docs):
    report = detect_gaps(list(docs.values()))
    themes = {t.name: t for t in report.themes}
    gen = themes["Generalisation beyond the training domain"]
    assert {"ClinNote-BERT", "RetroCite"} <= set(gen.papers)
    assert {"SparseTide", "FedDrift"} <= set(themes["Restrictive assumptions"].papers)
    assert {"FedDrift"} <= set(themes["Real-world deployment"].papers)
    assert report.themes[0].papers >= report.themes[-1].papers or len(report.themes[0].papers) >= len(
        report.themes[-1].papers
    )
    assert all(
        e.sentence and e.kind in ("limitation", "future_work") for t in report.themes for e in t.evidence
    )
    assert "###" in report.to_markdown() and report.to_dict()["themes"][0]["evidence"]


def test_gap_custom_themes_and_llm_directions(docs):
    report = detect_gaps(
        list(docs.values()), JSONLLM("1. Test on real deployments."), {"Privacy": ("privacy", "leaks")}
    )
    assert (
        [t.name for t in report.themes] == ["Privacy"]
        and report.themes[0].papers == ["ClinNote-BERT"]
        or report.themes[0].papers == ["FedDrift"]
    )
    assert report.method == "lexicon+llm" and report.directions.startswith("1.")
    assert len(report.unclassified) > 5
