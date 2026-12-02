from __future__ import annotations

import logging

from ..config import Settings
from .base import Embedder
from .hashing import HashingEmbedder
from .lsa import LSAEmbedder

log = logging.getLogger(__name__)


def build_embedder(settings: Settings) -> Embedder:
    """Pick the embedding backend. ``auto`` prefers BGE and falls back to LSA with a warning."""
    backend = settings.embedding_backend.lower()
    if backend == "hashing":
        return HashingEmbedder()
    if backend == "lsa":
        return LSAEmbedder()
    if backend in ("auto", "bge"):
        try:
            from .sentence_transformer import SentenceTransformerEmbedder

            return SentenceTransformerEmbedder(settings.embedding_model)
        except Exception as exc:  # missing extra, no network, bad model name...
            if backend == "bge":
                raise
            log.warning(
                "Could not load %s (%s). Falling back to the offline LSA embedder; "
                "install the 'models' extra and allow access to huggingface.co for BGE.",
                settings.embedding_model,
                exc.__class__.__name__,
            )
            return LSAEmbedder()
    raise ValueError(f"Unknown embedding backend '{settings.embedding_backend}'")
