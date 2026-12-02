import json

import pytest
from fastapi.testclient import TestClient

from conftest import PAPERS, make_riq
from researchiq.api.app import create_app
from researchiq.evaluation import chunk_contains, hit_at_k, load_qa, mrr, ndcg_at_k, recall_at_k, token_f1
from researchiq.evaluation.experiments import ExperimentRunner, bootstrap_ci, perturb_numbers
from researchiq.evaluation.report import render_report
from researchiq.evaluation.tracking import Tracker


def test_metrics_by_hand():
    e1, e2 = "Model A reaches 0.4.", "Model B reaches 0.5."
    ranked = ["noise", f"text {e1} more", "other", e2]
    assert recall_at_k(ranked, [e1, e2], 2) == 0.5 and recall_at_k(ranked, [e1, e2], 4) == 1.0
    assert hit_at_k(ranked, [e1], 1) == 0.0 and mrr(ranked, [e1, e2]) == 0.5
    import math

    assert ndcg_at_k(ranked, [e1, e2], 4, 2) == pytest.approx(
        (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    )
    assert chunk_contains("MODEL a reaches 0.4!", e1) and token_f1(
        "62% less memory [1]", "62% less memory"
    ) == pytest.approx(1.0)
    lo, hi = bootstrap_ci([0, 1, 1, 1, 0, 1, 1, 1])
    assert lo <= 0.75 <= hi


def test_perturb_numbers_changes_only_the_first_number():
    assert perturb_numbers("MSE of 0.412 and 0.440") == "MSE of 1.412 and 0.440"
    assert perturb_numbers("no digits here") is None
    assert perturb_numbers("reduces memory by 62%") != "reduces memory by 62%"


def test_eval_set_is_consistent_with_papers(qa_path):
    from build_sample_papers import PAPERS as FIXTURES

    corpus = " ".join(t for _, _, secs in FIXTURES.values() for _, t in secs)
    items = load_qa(qa_path)
    assert len(items) == 30 and {i.type for i in items} == {"factual", "comparison", "followup", "no_answer"}
    assert all(e in corpus for i in items for e in i.evidence)
    assert all(i.history for i in items if i.type == "followup") and sum(not i.answerable for i in items) == 3


def test_experiment_suite_end_to_end(settings, tmp_path):
    runner = ExperimentRunner(PAPERS, QA_PATH, settings, repeats=1)
    results = runner.run_all(Tracker(use_mlflow=False, runs_dir=tmp_path))
    runs = {(r["group"], r["name"]): r for r in results["runs"]}
    assert {g for g, _ in runs} == {
        "R1 embedding",
        "R2 retrieval",
        "R3 chunk size",
        "R4 scoping",
        "R5 memory",
        "R6 hallucination",
        "R7 end-to-end",
    }
    memory = runs[("R5 memory", "With memory")]["metrics"]["mrr"]
    assert memory > runs[("R5 memory", "No memory")]["metrics"]["mrr"]
    halluc = runs[("R6 hallucination", "Lexical faithfulness checker")]["metrics"]
    assert halluc["false_flag_rate_faithful"] == 0 and halluc["detect_number_change"] > 0.9
    for r in results["runs"]:
        if r["group"].startswith(("R1", "R2", "R3", "R4")):
            assert 0 <= r["metrics"]["mrr"] <= 1
    assert len((tmp_path / "experiments.jsonl").read_text().splitlines()) == len(results["runs"])
    assert "## R2. Retrieval configuration" in render_report(results) and "Hybrid (RRF)" in render_report(
        results
    )


QA_PATH = PAPERS.parents[1] / "data" / "eval" / "qa.jsonl"


def test_mlflow_logging(tmp_path):
    pytest.importorskip("mlflow")
    import mlflow

    Tracker(True, "riq-test", tracking_uri=f"sqlite:///{tmp_path / 'm.db'}").log_run(
        "R2/x", {"mode": "hybrid"}, {"recall@5": 0.9}
    )
    runs = mlflow.search_runs(experiment_names=["riq-test"])
    assert runs.iloc[0]["metrics.recall_at_5"] == 0.9


# ----------------------------------------------------------------------------- API
@pytest.fixture()
def client(settings):
    with TestClient(create_app(settings, make_riq(settings))) as c:
        yield c


def test_api_flow(client):
    health = client.get("/api/health").json()
    assert health["papers"] == 5 and health["llm"] == "extractive"
    papers = client.get("/api/papers").json()
    ids = {p["title"].split(":")[0]: p["doc_id"] for p in papers}

    first = client.post(
        "/api/ask", json={"question": "Which datasets is SparseTide evaluated on?", "session_id": "s1"}
    ).json()
    assert first["citations"][0]["page"] and first["scoped_to"] == [ids["SparseTide"]]
    second = client.post(
        "/api/ask", json={"question": "What are its limitations?", "session_id": "s1"}
    ).json()
    assert "stable dominant period" in second["answer"]
    fresh = client.post(
        "/api/ask", json={"question": "What are its limitations?", "session_id": "other"}
    ).json()
    assert fresh["scoped_to"] == []  # a different session has no memory
    assert client.delete("/api/sessions/s1").status_code == 200

    summary = client.get(f"/api/papers/{ids['LagMixer']}/summary").json()
    assert "**Results**" in summary["markdown"]
    cmp_ = client.post("/api/compare", json={"paper_ids": [ids["SparseTide"], ids["LagMixer"]]}).json()
    assert cmp_["shared_datasets"] == ["ETTh1", "Weather"] and "Head to head" in cmp_["markdown"]
    gaps = client.post("/api/gaps", json={}).json()
    assert gaps["themes"] and gaps["method"] == "lexicon"
    hits = client.get("/api/search", params={"q": "federated clients drift", "k": 3, "mode": "bm25"}).json()
    assert hits[0]["doc"].startswith("FedDrift")


def test_api_errors_and_upload_rules(client, papers_dir):
    assert client.post("/api/ask", json={"question": "x"}).status_code == 422
    assert (
        client.post("/api/ask", json={"question": "valid question", "paper_ids": ["nope"]}).status_code == 404
    )
    assert client.post("/api/compare", json={"paper_ids": ["a"]}).status_code == 422
    assert client.get("/api/papers/nope/summary").status_code == 404
    assert client.get("/api/search", params={"q": "ok term", "mode": "weird"}).status_code == 422
    assert client.post("/api/papers", files=[("files", ("a.txt", b"hello", "text/plain"))]).status_code == 422
    assert (
        client.post("/api/papers", files=[("files", ("a.pdf", b"nope", "application/pdf"))]).status_code
        == 422
    )
    pdf = (papers_dir / "retrocite.pdf").read_bytes()
    ok = client.post("/api/papers", files=[("files", ("../../x/retrocite.pdf", pdf, "application/pdf"))])
    assert ok.status_code == 201 and ok.json()["indexed"][0]["name"] == "retrocite.pdf"
    assert client.get("/api/papers").json().__len__() == 5  # same bytes: replaced, not duplicated
    assert client.delete(f"/api/papers/{ok.json()['indexed'][0]['doc_id']}").status_code == 200
    assert client.delete("/api/papers/nope").status_code == 404


def test_api_size_limit_and_key(settings):
    from dataclasses import replace

    tiny = replace(settings, max_upload_mb=1, api_key="k3y")
    with TestClient(create_app(tiny, make_riq(tiny))) as c:
        assert c.get("/api/health").status_code == 200 and c.get("/api/papers").status_code == 401
        h = {"X-API-Key": "k3y"}
        assert c.get("/api/papers", headers={"X-API-Key": "bad"}).status_code == 401
        assert (
            c.post(
                "/api/papers", headers=h, files=[("files", ("big.pdf", b"0" * 1_200_000, "application/pdf"))]
            ).status_code
            == 422
        )
        assert c.post("/api/ask", headers=h, json={"question": "How long must it train?"}).status_code == 200


def test_cli_roundtrip(monkeypatch, tmp_path, papers_dir, capsys):
    from researchiq.cli import main

    for k, v in {
        "RIQ_DATA_DIR": str(tmp_path / "s"),
        "RIQ_CHROMA_PATH": "",
        "RIQ_EMBEDDING_BACKEND": "lsa",
        "RIQ_RERANKER_BACKEND": "lexical",
        "RIQ_LLM_BACKEND": "extractive",
    }.items():
        monkeypatch.setenv(k, v)
    assert main(["add", str(papers_dir)]) == 0 and "5 papers" in capsys.readouterr().out
    assert main(["ask", "What optimizer does LagMixer use?"]) == 0 and "AdamW" in capsys.readouterr().out
    assert main(["ask", "--json", "What does RetroCite do?", "--paper", "RetroCite"]) == 0
    assert json.loads(capsys.readouterr().out)["scoped_to"]
    assert main(["summarize", "FedDrift"]) == 0 and "FedDrift" in capsys.readouterr().out
    assert main(["compare", "SparseTide", "LagMixer"]) == 0 and "Head to head" in capsys.readouterr().out
    assert main(["gaps"]) == 0 and "###" in capsys.readouterr().out
    assert (
        main(["search", "citation recommendation", "-k", "2"]) == 0 and "RetroCite" in capsys.readouterr().out
    )
    with pytest.raises(SystemExit):
        main(["summarize", "NoSuchPaper"])
