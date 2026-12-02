import pytest

from researchiq.generation import NO_ANSWER
from researchiq.pipeline import AskConfig, ResearchIQ
from researchiq.retrieval import ChromaStore, PaperIndex


def test_library_listing(riq):
    papers = riq.index.list_papers()
    assert (
        len(papers) == 5
        and all(p.n_pages == 3 and p.abstract for p in papers)
        and len(riq.index) == len(riq.index.store.collection.get()["ids"])
    )


def test_answer_with_paper_section_page_citation(riq):
    r = riq.ask("How much GPU memory does SparseTide save?")
    assert "62% less GPU memory" in r.answer
    c = r.citations[0]
    assert c.doc.startswith("SparseTide") and c.section == "Results" and c.page == 2
    assert (
        r.faithfulness.score == 1.0
        and r.scoped_to
        and set(r.timings) >= {"resolve", "retrieve", "rerank", "generate", "verify", "total"}
    )


def test_named_paper_scoping_restricts_retrieval(riq, ids):
    r = riq.ask("What learning rate does LagMixer use?")
    assert r.scoped_to == [ids["LagMixer"]] and {x.chunk.doc_id for x in r.retrieved} == {ids["LagMixer"]}
    unscoped = riq.ask("What learning rate is used?", config=AskConfig(scope_by_mention=False))
    assert len({x.chunk.doc_id for x in unscoped.retrieved}) > 1


def test_explicit_paper_selection_wins(riq, ids):
    r = riq.ask("Which datasets does it evaluate on?", paper_ids=[ids["FedDrift"]])
    assert {x.chunk.doc_id for x in r.retrieved} == {ids["FedDrift"]} and "FEMNIST" in r.answer


def test_conversation_memory_resolves_follow_ups(riq, ids):
    memory = riq.new_memory()
    first = riq.ask("Which datasets is SparseTide evaluated on?", memory)
    assert first.scoped_to == [ids["SparseTide"]]
    second = riq.ask("What are its limitations?", memory)
    assert second.scoped_to == [ids["SparseTide"]] and "(context:" in second.standalone
    assert "stable dominant period" in second.answer
    assert len(memory.history()) == 2


def test_cross_paper_comparison_question(riq):
    r = riq.ask("How do SparseTide and LagMixer compare on ETTh1 at a horizon of 720?")
    assert (
        "0.425" in r.answer
        and "0.412" in r.answer
        and {c.doc.split(":")[0] for c in r.citations} >= {"LagMixer"}
    )


def test_off_topic_question_abstains(riq):
    r = riq.ask("zebra quantum xylophone astrophysics")
    assert r.abstained and r.answer == NO_ANSWER


def test_hallucinated_sentences_are_removed_and_reported(riq):
    class Liar:
        def answer(self, question, blocks, history=None):
            from researchiq.generation import GeneratedAnswer

            return GeneratedAnswer(
                "SparseTide uses 62% less GPU memory than a full-attention Transformer [1]. SparseTide won the 2025 best paper award [1]."
            )

    original = riq.answerer
    riq.answerer = Liar()
    try:
        strict = riq.ask(
            "How much GPU memory does SparseTide save?", config=AskConfig(strip_unsupported=True)
        )
        lenient = riq.ask(
            "How much GPU memory does SparseTide save?", config=AskConfig(strip_unsupported=False)
        )
    finally:
        riq.answerer = original
    assert "award" not in strict.answer and "62%" in strict.answer and strict.removed_claims
    assert "award" in lenient.answer and lenient.faithfulness.score < 1.0 and not lenient.removed_claims


def test_search_modes_and_scope(riq, ids):
    hits = riq.search("how much memory does sparse attention save", 3, "vector")
    assert hits and hits[0].chunk.doc_id == ids["SparseTide"]
    assert all(
        h.chunk.doc_id == ids["RetroCite"]
        for h in riq.search("reranking latency", 5, "bm25", [ids["RetroCite"]])
    )


def test_paper_level_features_and_unknown_ids(riq, ids):
    assert riq.summarize(ids["FedDrift"]).title.startswith("FedDrift")
    assert len(riq.compare([ids["SparseTide"], ids["LagMixer"]]).head_to_head) == 2
    assert riq.research_gaps().themes
    with pytest.raises(KeyError):
        riq.summarize("nope")


def test_remove_paper_and_empty_library(settings, papers_dir):
    from conftest import make_riq

    r = make_riq(settings, load=False)
    assert "No papers" in r.ask("anything at all?").answer
    records = r.add_directory(papers_dir)
    assert r.index.remove_paper(records[0].doc_id) and not r.index.remove_paper(records[0].doc_id)
    assert len(r.index.papers) == 4 and len(r.index) == r.index.store.count()
    again = r.add_pdf(papers_dir / "lagmixer.pdf")  # re-adding an existing paper replaces it
    assert len(r.index.papers) == 4 and again.n_chunks and len(r.index) == r.index.store.count()


def test_persistence_roundtrip(settings, papers_dir):
    from conftest import make_riq

    first = make_riq(settings)
    first.index.save()
    second = ResearchIQ(
        settings,
        index=PaperIndex(settings, embedder=first.index.embedder.__class__(), store=ChromaStore("copy")),
        use_llm_from_settings=False,
    )
    assert second.index.load() == len(first.index) and set(second.index.papers) == set(first.index.papers)
    assert second.index.documents and second.summarize(next(iter(second.index.papers))).fields["method"]
    assert second.ask("What optimizer does LagMixer use?").citations
    empty = PaperIndex(settings, embedder=first.index.embedder.__class__(), store=ChromaStore("none"))
    settings.data_dir = settings.data_dir / "elsewhere"
    assert empty.load() == 0
