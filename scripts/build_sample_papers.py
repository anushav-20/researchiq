"""Build five FICTIONAL research papers as PDFs for demos, tests and experiments.

The papers, authors, datasets-as-used and every number are invented. Each PDF carries a footer saying so.
They exist because the sandbox this project was built in could not download real papers, and because a
fixed corpus with known facts is what makes the evaluation reproducible.

`PAPERS` is the single source of truth; ``tests/test_eval_set.py`` checks every evidence sentence in
``data/eval/qa.jsonl`` against it.

Usage:  python scripts/build_sample_papers.py
"""

from __future__ import annotations

from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "sample_papers"

# slug -> (title, authors, [(heading, text)])
PAPERS: dict[str, tuple[str, str, list[tuple[str, str]]]] = {
    "sparsetide": (
        "SparseTide: Period-Aware Sparse Attention for Long-Horizon Forecasting",
        "Mira Okafor, Jonas Lindqvist",
        [
            (
                "Abstract",
                "Long-horizon forecasting with Transformers is limited by the quadratic cost of self-attention. We propose SparseTide, a sparse attention model that restricts each query to a learned set of periodic lags. SparseTide reduces memory use by 62% compared with a full-attention baseline. On the ETTh1 and Weather datasets it lowers mean squared error (MSE) by 8.4% on average.",
            ),
            (
                "1 Introduction",
                "Forecasting electricity load, weather and traffic requires models that look hundreds of steps back. Full self-attention scales quadratically with sequence length, which makes horizons beyond 720 steps expensive. We observe that most useful attention weights fall on lags that are multiples of a dominant period.",
            ),
            (
                "2 Related Work",
                "Informer and Autoformer reduce attention cost with probabilistic sampling and auto-correlation. Linear models such as DLinear show that simple baselines can be competitive on long horizons.",
            ),
            (
                "3 Method",
                "SparseTide first estimates the dominant period of each input window with a fast Fourier transform. It then builds a sparse attention mask that keeps only lags at multiples of that period plus a local window of 24 steps. The model has 4 encoder layers with 8 attention heads and a hidden size of 128. We train with the Adam optimizer at a learning rate of 0.0005 for 30 epochs.",
            ),
            (
                "4 Experiments",
                "We evaluate on ETTh1, a benchmark of electricity transformer temperature with hourly readings, and on Weather, which has 21 meteorological indicators recorded every 10 minutes. We compare against Informer, Autoformer and DLinear using a lookback window of 336 steps. All results are averaged over 3 random seeds.",
            ),
            (
                "5 Results",
                "On ETTh1 with a horizon of 720 steps, SparseTide reaches an MSE of 0.412 while DLinear reaches 0.440 and Informer reaches 1.038. On Weather with a horizon of 720 steps, SparseTide reaches an MSE of 0.318 against 0.341 for DLinear. SparseTide uses 62% less GPU memory than a full-attention Transformer at a horizon of 720 steps.",
            ),
            (
                "6 Limitations",
                "SparseTide assumes a stable dominant period, so its accuracy drops on series with changing seasonality. We evaluated only univariate and low-dimensional multivariate series, and have not tested datasets with more than 321 variables.",
            ),
            (
                "7 Conclusion and Future Work",
                "SparseTide shows that period-aware sparsity makes long-horizon forecasting cheaper without hurting accuracy. Future work includes learning the period jointly with the model and testing on irregularly sampled data.",
            ),
        ],
    ),
    "lagmixer": (
        "LagMixer: An All-MLP Baseline for Time Series Forecasting",
        "Tomas Weiss, Aiko Tanaka",
        [
            (
                "Abstract",
                "We ask whether attention is necessary for long-horizon forecasting. LagMixer is a lightweight model built only from MLP layers that mix information across time lags and across channels. LagMixer matches Transformer-based models on four benchmarks while training 5 times faster.",
            ),
            (
                "1 Introduction",
                "Recent forecasting work has leaned on Transformers, but simple linear baselines have been surprisingly strong. We study how far a purely MLP-based architecture can go.",
            ),
            (
                "2 Related Work",
                "MLP-Mixer introduced token mixing for vision. TSMixer adapted it to forecasting with time-mixing and feature-mixing layers.",
            ),
            (
                "3 Method",
                "LagMixer stacks 6 mixing blocks. Each block applies a lag-mixing MLP along the time axis and a channel-mixing MLP along the variable axis, with residual connections and layer normalisation. The model has 1.2 million parameters. We train with the AdamW optimizer at a learning rate of 0.001 for 20 epochs.",
            ),
            (
                "4 Experiments",
                "We evaluate on ETTh1, Weather, Electricity and Traffic. Baselines are SparseTide, Autoformer and DLinear. The lookback window is 336 steps and results are averaged over 5 random seeds.",
            ),
            (
                "5 Results",
                "On ETTh1 with a horizon of 720 steps, LagMixer reaches an MSE of 0.425, compared with 0.412 for SparseTide. On Weather with a horizon of 720 steps, LagMixer reaches an MSE of 0.329. LagMixer trains 5 times faster than Autoformer on Electricity.",
            ),
            (
                "6 Limitations",
                "LagMixer has a fixed input length and cannot handle variable-length series without padding. Its accuracy on Traffic, which has 862 variables, is below that of attention-based models.",
            ),
            (
                "7 Conclusion and Future Work",
                "A purely MLP-based model is a strong and cheap baseline for forecasting. Future work includes adding a small amount of attention to improve results on high-dimensional series such as Traffic.",
            ),
        ],
    ),
    "retrocite": (
        "RetroCite: Retrieval-Augmented Citation Recommendation",
        "Priya Raman, Lucas Ferreira",
        [
            (
                "Abstract",
                "Researchers often struggle to find papers to cite for a claim. We present RetroCite, a retrieval-augmented system that recommends citations for a sentence in a draft. RetroCite combines a BM25 retriever with a dense retriever and a cross-encoder reranker. On the S2Cite benchmark it improves Recall@10 from 0.52 to 0.63 over a dense-only baseline.",
            ),
            (
                "1 Introduction",
                "Citation recommendation helps authors find supporting work. Prior systems rely on either keyword matching or dense embeddings, and each misses relevant papers that the other finds.",
            ),
            (
                "2 Related Work",
                "SPECTER learns document embeddings from citation graphs. Hybrid retrieval has been studied in open-domain question answering but rarely for citation recommendation.",
            ),
            (
                "3 Method",
                "RetroCite retrieves 100 candidates with BM25 and 100 with a dense bi-encoder, and merges them with reciprocal rank fusion. A cross-encoder trained on 40,000 citation contexts then reranks the top 50. The cross-encoder is a 110 million parameter BERT model fine-tuned for 3 epochs.",
            ),
            (
                "4 Experiments",
                "We evaluate on S2Cite, which contains 25,000 citation contexts from computer science papers, and on ACL-ARC, which contains 11,000 contexts. We report Recall@10 and mean reciprocal rank (MRR).",
            ),
            (
                "5 Results",
                "On S2Cite, RetroCite reaches a Recall@10 of 0.63 and an MRR of 0.41. The dense-only baseline reaches a Recall@10 of 0.52 and an MRR of 0.33. Removing the cross-encoder lowers Recall@10 to 0.58.",
            ),
            (
                "6 Limitations",
                "RetroCite was trained only on computer science papers and may not transfer to other fields. Reranking 50 candidates adds 180 ms of latency per query.",
            ),
            (
                "7 Conclusion and Future Work",
                "Hybrid retrieval with reranking gives a clear gain for citation recommendation. Future work includes citation graph features and evaluation on biomedical literature.",
            ),
        ],
    ),
    "clinnote_bert": (
        "ClinNote-BERT: Domain Adaptation for Clinical Notes",
        "Hannah Osei, Dmitri Volkov",
        [
            (
                "Abstract",
                "Clinical notes contain abbreviations and shorthand that general language models handle poorly. We introduce ClinNote-BERT, a BERT model adapted to clinical notes with continued pre-training and abbreviation-aware tokenization. ClinNote-BERT improves F1 on named entity recognition by 4.7 points over BioBERT.",
            ),
            (
                "1 Introduction",
                "Hospitals produce large volumes of free-text notes. Extracting medications and diagnoses from them supports research and decision support, but note text differs sharply from published biomedical text.",
            ),
            (
                "2 Related Work",
                "BioBERT and ClinicalBERT adapt BERT to biomedical and clinical text. Abbreviation expansion has been treated as a separate pre-processing step.",
            ),
            (
                "3 Method",
                "ClinNote-BERT continues pre-training BERT-base on 2.1 million de-identified notes for 100,000 steps. We add 3,000 clinical abbreviations to the vocabulary so they are not split into word pieces. Fine-tuning uses a learning rate of 0.00002 and a batch size of 32.",
            ),
            (
                "4 Experiments",
                "We evaluate on i2b2-2010 for concept extraction and on MedNLI for natural language inference. We compare with BioBERT and ClinicalBERT. Each result is the mean of 5 runs.",
            ),
            (
                "5 Results",
                "On i2b2-2010, ClinNote-BERT reaches an F1 of 89.3 while BioBERT reaches 84.6. On MedNLI, ClinNote-BERT reaches an accuracy of 83.1 against 81.7 for ClinicalBERT.",
            ),
            (
                "6 Limitations",
                "All pre-training notes come from a single hospital system, so the model may not generalise to other institutions. We did not evaluate on notes written in languages other than English.",
            ),
            (
                "7 Conclusion and Future Work",
                "Domain-specific pre-training and abbreviation-aware tokenization both help clinical text. Future work includes multi-institution pre-training and multilingual notes.",
            ),
        ],
    ),
    "feddrift": (
        "FedDrift: Federated Learning under Client-Level Concept Drift",
        "Sana Qureshi, Elias Berg",
        [
            (
                "Abstract",
                "Federated learning assumes that each client's data distribution is stable, but real deployments drift over time. FedDrift detects drift on each client and clusters clients with similar drift to train separate models. On the FEMNIST benchmark under synthetic drift, FedDrift improves accuracy by 9.1 points over FedAvg.",
            ),
            (
                "1 Introduction",
                "In federated learning, data stays on devices, which makes it hard to notice that a client's distribution has changed. A single global model degrades when different clients drift in different ways.",
            ),
            (
                "2 Related Work",
                "FedAvg averages client updates into a global model. Clustered federated learning groups clients by gradient similarity but assumes static data.",
            ),
            (
                "3 Method",
                "Each client monitors its loss with a sliding window of 20 rounds and signals drift when the loss rises by more than 2 standard deviations. The server clusters drifting clients using the cosine similarity of their model updates and trains one model per cluster. We use 100 clients and sample 10 clients per round.",
            ),
            (
                "4 Experiments",
                "We evaluate on FEMNIST and on a synthetic drift version of CIFAR-10. We compare against FedAvg and Clustered FL. Experiments run for 200 rounds and are averaged over 3 seeds.",
            ),
            (
                "5 Results",
                "On FEMNIST under drift, FedDrift reaches an accuracy of 78.4% and FedAvg reaches 69.3%. On drifted CIFAR-10, FedDrift reaches 64.2% against 58.9% for Clustered FL. FedDrift increases communication cost by 12%.",
            ),
            (
                "6 Limitations",
                "FedDrift needs clients to report a drift signal, which leaks some information about their data. We only simulated drift, and have not tested it on a real deployment.",
            ),
            (
                "7 Conclusion and Future Work",
                "Detecting drift per client and clustering clients is an effective way to keep federated models accurate. Future work includes privacy-preserving drift signals and deployment on real devices.",
            ),
        ],
    ),
}


def build_pdf(path: Path, title: str, authors: str, sections: list[tuple[str, str]]) -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("T", parent=styles["Title"], fontSize=18, leading=22)
    head = ParagraphStyle("H", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=13)
    body = ParagraphStyle("B", parent=styles["BodyText"], fontSize=10, leading=14)
    note = ParagraphStyle("N", parent=body, fontSize=8, textColor="#666666")
    story = [
        Paragraph(title, title_style),
        Paragraph(authors, styles["Normal"]),
        Spacer(1, 8),
        Paragraph("Fictional paper generated for the ResearchIQ demo. Not a real publication.", note),
        Spacer(1, 12),
    ]
    for i, (heading, text) in enumerate(sections):
        story += [Paragraph(heading, head), Paragraph(text, body), Spacer(1, 6)]
        if i in (2, 5):  # force a few page breaks so citations carry different page numbers
            story.append(PageBreak())
    story += [
        Paragraph("References", head),
        Paragraph(
            "[1] Omitted in this fictional fixture. Informer, Autoformer, DLinear and others are cited by name only.",
            body,
        ),
    ]
    SimpleDocTemplate(str(path), pagesize=A4, title=title, author=authors).build(story)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for slug, (title, authors, sections) in PAPERS.items():
        build_pdf(OUT / f"{slug}.pdf", title, authors, sections)
        print("wrote", slug)


if __name__ == "__main__":
    main()
