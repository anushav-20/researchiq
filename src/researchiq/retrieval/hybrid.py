"""Rank fusion for hybrid search."""

from __future__ import annotations

from collections import defaultdict


def reciprocal_rank_fusion(
    rankings: list[list[str]], k: int = 60, weights: list[float] | None = None
) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score(d) = sum_i w_i / (k + rank_i(d)). Uses ranks only, so no score calibration is needed."""
    weights = weights or [1.0] * len(rankings)
    fused: dict[str, float] = defaultdict(float)
    for weight, ranking in zip(weights, rankings, strict=True):
        for rank, item in enumerate(ranking, start=1):
            fused[item] += weight / (k + rank)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))


def _minmax(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    if hi - lo < 1e-12:
        return dict.fromkeys(scores, 1.0)
    return {key: (value - lo) / (hi - lo) for key, value in scores.items()}


def weighted_fusion(
    dense: dict[str, float], sparse: dict[str, float], alpha: float = 0.5
) -> list[tuple[str, float]]:
    """alpha * normalised dense score + (1 - alpha) * normalised BM25 score. Items missing from one list score 0 there."""
    d, s = _minmax(dense), _minmax(sparse)
    fused = {key: alpha * d.get(key, 0.0) + (1.0 - alpha) * s.get(key, 0.0) for key in set(d) | set(s)}
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
