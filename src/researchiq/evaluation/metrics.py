"""Retrieval and answer metrics.

Relevance is defined by evidence sentences: a retrieved chunk is relevant if it contains at least one of the
question's evidence sentences verbatim. That keeps the labels valid for any chunking strategy.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from .dataset import chunk_contains


def recall_at_k(ranked_texts: Sequence[str], evidence: Sequence[str], k: int) -> float:
    """Fraction of the evidence sentences found in at least one of the top-k chunks."""
    if not evidence:
        return 0.0
    top = ranked_texts[:k]
    return sum(any(chunk_contains(t, e) for t in top) for e in evidence) / len(evidence)


def hit_at_k(ranked_texts: Sequence[str], evidence: Sequence[str], k: int) -> float:
    """1 if any top-k chunk contains any evidence sentence."""
    return float(any(chunk_contains(t, e) for t in ranked_texts[:k] for e in evidence))


def precision_at_k(ranked_texts: Sequence[str], evidence: Sequence[str], k: int) -> float:
    top = ranked_texts[:k]
    return sum(any(chunk_contains(t, e) for e in evidence) for t in top) / k if top else 0.0


def mrr(ranked_texts: Sequence[str], evidence: Sequence[str]) -> float:
    """Reciprocal rank of the first relevant chunk (0 if none was retrieved)."""
    for rank, text in enumerate(ranked_texts, start=1):
        if any(chunk_contains(text, e) for e in evidence):
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_texts: Sequence[str], evidence: Sequence[str], k: int, total_relevant: int) -> float:
    """Binary-gain NDCG. ``total_relevant`` is the number of relevant chunks in the whole index (for the ideal ranking)."""
    gains = [1.0 if any(chunk_contains(t, e) for e in evidence) else 0.0 for t in ranked_texts[:k]]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(k, total_relevant)))
    return dcg / ideal if ideal else 0.0


def token_f1(prediction: str, reference: str) -> float:
    """Word-level F1 between an answer and the reference answer (citation markers ignored)."""

    def words(text: str) -> list[str]:
        return re.sub(r"\[\d+\]", " ", text.lower()).replace(",", "").split()

    pred, ref = words(prediction), words(reference)
    if not pred or not ref:
        return 0.0
    common = 0
    ref_pool = list(ref)
    for w in pred:
        if w in ref_pool:
            ref_pool.remove(w)
            common += 1
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)
