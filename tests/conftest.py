from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from researchiq.chunking import PaperChunker  # noqa: E402
from researchiq.config import Settings  # noqa: E402
from researchiq.embeddings import LSAEmbedder  # noqa: E402
from researchiq.pipeline import ResearchIQ  # noqa: E402
from researchiq.retrieval import ChromaStore, LexicalReranker, PaperIndex  # noqa: E402

PAPERS = ROOT / "data" / "sample_papers"
QA = ROOT / "data" / "eval" / "qa.jsonl"


@pytest.fixture(scope="session")
def papers_dir() -> Path:
    return PAPERS


@pytest.fixture(scope="session")
def qa_path() -> Path:
    return QA


@pytest.fixture()
def settings(tmp_path) -> Settings:
    return replace(
        Settings(),
        data_dir=tmp_path / "storage",
        chroma_path="",
        embedding_backend="lsa",
        reranker_backend="lexical",
        llm_backend="extractive",
    )


def make_riq(settings: Settings, load: bool = True) -> ResearchIQ:
    index = PaperIndex(
        settings,
        embedder=LSAEmbedder(),
        chunker=PaperChunker(700, 100),
        store=ChromaStore(settings.collection),
    )
    riq = ResearchIQ(settings, index=index, reranker=LexicalReranker(), use_llm_from_settings=False)
    riq.reranker = LexicalReranker(index.bm25.idf)
    if load:
        riq.add_directory(PAPERS)
    return riq


@pytest.fixture(scope="session")
def riq(tmp_path_factory) -> ResearchIQ:
    """The five sample papers, indexed once and shared by read-only tests."""
    settings = replace(
        Settings(),
        data_dir=tmp_path_factory.mktemp("riq"),
        chroma_path="",
        embedding_backend="lsa",
        reranker_backend="lexical",
        llm_backend="extractive",
    )
    return make_riq(settings)


@pytest.fixture(scope="session")
def ids(riq) -> dict[str, str]:
    """short name -> paper id"""
    return {p.title.split(":")[0]: pid for pid, p in riq.index.papers.items()}
