import fitz
import pytest

from researchiq.chunking import PaperChunker
from researchiq.ingestion import PaperParseError, load_paper_bytes, load_paper_path, load_papers_dir


def test_parses_title_authors_sections_and_pages(papers_dir):
    doc = load_paper_path(papers_dir / "sparsetide.pdf")
    assert doc.title == "SparseTide: Period-Aware Sparse Attention for Long-Horizon Forecasting"
    assert doc.authors == "Mira Okafor, Jonas Lindqvist"
    headings = [s.heading for s in doc.sections]
    assert headings == [
        "Abstract",
        "Introduction",
        "Related Work",
        "Method",
        "Experiments",
        "Results",
        "Limitations",
        "Conclusion and Future Work",
    ]
    pages = {s.heading: s.page for s in doc.sections}
    assert pages["Abstract"] == 1 and pages["Method"] == 2 and pages["Limitations"] == 3
    assert doc.abstract.startswith("Long-horizon forecasting")


def test_references_are_not_indexed(papers_dir):
    for doc in load_papers_dir(papers_dir):
        assert all("references" not in s.heading.lower() for s in doc.sections)
        assert "Omitted in this fictional fixture" not in doc.text


def test_all_five_papers_parse_with_distinct_ids(papers_dir):
    docs = load_papers_dir(papers_dir)
    assert len(docs) == 5 and len({d.doc_id for d in docs}) == 5
    assert all(len(d.sections) == 8 for d in docs)


def test_bad_input_raises_parse_error():
    with pytest.raises(PaperParseError):
        load_paper_bytes("x.pdf", b"not a pdf")
    blank = fitz.open()
    blank.new_page()
    with pytest.raises(PaperParseError):
        load_paper_bytes("blank.pdf", blank.tobytes())


def test_headings_detected_without_numbers_by_size_and_bold():
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 90), "A Tiny Paper About Rockets", fontsize=20, fontname="hebo")
    y = 130
    for heading, body in (
        ("Overview", "Rockets burn fuel to produce thrust and reach orbit."),
        ("Findings", "Larger engines consumed more fuel in every test run we did."),
    ):
        page.insert_text((72, y), heading, fontsize=14, fontname="hebo")
        page.insert_text((72, y + 22), body, fontsize=10, fontname="helv")
        y += 70
    doc = load_paper_bytes("tiny.pdf", pdf.tobytes())
    assert doc.title == "A Tiny Paper About Rockets"
    assert [s.heading for s in doc.sections] == ["Overview", "Findings"]


def test_chunker_keeps_sections_and_titles(papers_dir):
    doc = load_paper_path(papers_dir / "lagmixer.pdf")
    chunks = PaperChunker(200, 30).chunk(doc)
    assert len(chunks) > len(doc.sections)
    assert all(c.doc_name == doc.title and c.section and c.page for c in chunks)
    by_section = {s.heading: s.text for s in doc.sections}
    assert all(c.text.split(". ")[0][:30] in by_section[c.section] for c in chunks)
    assert max(len(c.text) for c in chunks) <= 200
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_every_evidence_sentence_survives_pdf_parsing_and_chunking(papers_dir, qa_path):
    from researchiq.evaluation.dataset import chunk_contains, load_qa

    chunks = [c for d in load_papers_dir(papers_dir) for c in PaperChunker(700, 100).chunk(d)]
    missing = [
        e for q in load_qa(qa_path) for e in q.evidence if not any(chunk_contains(c.text, e) for c in chunks)
    ]
    assert missing == []
