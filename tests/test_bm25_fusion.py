from researchiq.retrieval import BM25Index, reciprocal_rank_fusion, weighted_fusion

DOCS = [
    "annual leave policy for new employees",
    "expense approval thresholds and limits",
    "error code FLW-4290 rate limit exceeded",
    "leave encashment each December",
]


def test_bm25_ranks_exact_identifier_first():
    idx = BM25Index()
    idx.build(DOCS)
    assert idx.search("FLW-4290", 3)[0][0] == 2


def test_bm25_stemming_matches_plurals():
    idx = BM25Index()
    idx.build(DOCS)
    assert idx.search("employee policies", 1)[0][0] == 0


def test_bm25_unknown_terms_have_high_idf_and_no_hits():
    idx = BM25Index()
    idx.build(DOCS)
    assert idx.idf("zzzz") > idx.idf("leave")
    assert idx.search("zzzz", 3) == []


def test_bm25_empty_index():
    idx = BM25Index()
    idx.build([])
    assert idx.search("anything") == []


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])
    assert [k for k, _ in fused[:2]] == ["a", "b"] or [k for k, _ in fused[:2]] == ["b", "a"]
    assert {k for k, _ in fused} == {"a", "b", "c", "d"}
    assert fused[-1][0] in {"c", "d"}


def test_rrf_weights_shift_the_winner():
    even = reciprocal_rank_fusion([["a", "b"], ["b", "a"]])
    sparse_heavy = reciprocal_rank_fusion([["a", "b"], ["b", "a"]], weights=[1.0, 3.0])
    assert sparse_heavy[0][0] == "b" and even[0][1] == even[1][1]


def test_weighted_fusion_alpha_extremes():
    dense, sparse = {"a": 0.9, "b": 0.1}, {"a": 1.0, "b": 9.0}
    assert weighted_fusion(dense, sparse, 1.0)[0][0] == "a"
    assert weighted_fusion(dense, sparse, 0.0)[0][0] == "b"
