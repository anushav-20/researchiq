import numpy as np
import pytest

from researchiq.config import Settings
from researchiq.embeddings import HashingEmbedder, LSAEmbedder, build_embedder

TEXTS = [
    "annual leave policy for employees",
    "expense reimbursement and travel",
    "password and security rules",
    "annual leave carry over rules",
    "travel expense approval limits",
]


def test_hashing_is_deterministic_and_normalised():
    e = HashingEmbedder(128)
    a, b = e.embed_documents(TEXTS), e.embed_documents(TEXTS)
    assert np.allclose(a, b) and np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)


def test_hashing_similar_texts_are_closer():
    e = HashingEmbedder()
    v = e.embed_documents(["annual leave policy", "annual leave rules", "server password rotation"])
    assert v[0] @ v[1] > v[0] @ v[2]


def test_lsa_requires_fit():
    with pytest.raises(RuntimeError):
        LSAEmbedder().embed_documents(["x"])


def test_lsa_embeds_after_fit_and_groups_topics():
    e = LSAEmbedder(n_components=4)
    e.fit(TEXTS)
    assert e.requires_fit and e.dim <= 4
    v = e.embed_documents(TEXTS)
    assert v[0] @ v[3] > v[0] @ v[2]
    assert e.embed_query("leave policy").shape == (e.dim,)


def test_factory_backends():
    assert isinstance(build_embedder(Settings(embedding_backend="hashing")), HashingEmbedder)
    assert isinstance(build_embedder(Settings(embedding_backend="lsa")), LSAEmbedder)
    with pytest.raises(ValueError):
        build_embedder(Settings(embedding_backend="nope"))


def test_auto_falls_back_to_lsa_without_models(monkeypatch):
    import researchiq.embeddings.sentence_transformer as st

    def boom(*a, **k):
        raise OSError("no network")

    monkeypatch.setattr(st, "SentenceTransformerEmbedder", boom)
    assert isinstance(build_embedder(Settings(embedding_backend="auto")), LSAEmbedder)
    with pytest.raises(OSError):
        build_embedder(Settings(embedding_backend="bge"))
