from __future__ import annotations

from dataclasses import dataclass

from ..schemas import Retrieved
from .hybrid import reciprocal_rank_fusion, weighted_fusion
from .index import PaperIndex


@dataclass
class RetrievalParams:
    mode: str = "hybrid"  # vector | bm25 | hybrid
    fusion: str = "rrf"  # rrf | weighted
    candidate_k: int = 20
    dense_weight: float = 1.0
    sparse_weight: float = 1.0
    alpha: float = 0.5  # weighted fusion only


class Retriever:
    """Semantic (ChromaDB), keyword (BM25) or hybrid retrieval, optionally restricted to some papers."""

    def __init__(self, index: PaperIndex) -> None:
        self.index = index

    def retrieve(
        self, query: str, k: int, params: RetrievalParams | None = None, doc_ids: list[str] | None = None
    ) -> list[Retrieved]:
        params = params or RetrievalParams()
        n = max(k, params.candidate_k)
        if params.mode == "vector":
            hits = self.index.search_vector(query, n, doc_ids)
            return [Retrieved(c, s, "vector", {"vector": r}) for r, (c, s) in enumerate(hits, 1)][:k]
        if params.mode == "bm25":
            hits = self.index.search_bm25(query, n, doc_ids)
            return [Retrieved(c, s, "bm25", {"bm25": r}) for r, (c, s) in enumerate(hits, 1)][:k]

        dense = self.index.search_vector(query, n, doc_ids)
        sparse = self.index.search_bm25(query, n, doc_ids)
        by_id = {c.chunk_id: c for c, _ in dense} | {c.chunk_id: c for c, _ in sparse}
        ranks = {
            "vector": {c.chunk_id: r for r, (c, _) in enumerate(dense, 1)},
            "bm25": {c.chunk_id: r for r, (c, _) in enumerate(sparse, 1)},
        }
        if params.fusion == "weighted":
            fused = weighted_fusion(
                {c.chunk_id: s for c, s in dense}, {c.chunk_id: s for c, s in sparse}, params.alpha
            )
        else:
            fused = reciprocal_rank_fusion(
                [[c.chunk_id for c, _ in dense], [c.chunk_id for c, _ in sparse]],
                weights=[params.dense_weight, params.sparse_weight],
            )
        return [
            Retrieved(by_id[cid], score, "hybrid", {m: r[cid] for m, r in ranks.items() if cid in r})
            for cid, score in fused[:k]
        ]
