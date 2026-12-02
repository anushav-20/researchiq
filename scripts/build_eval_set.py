"""Build ``data/eval/qa.jsonl`` for the five fictional sample papers.

``evidence`` sentences must appear verbatim in the papers (checked by a test). A retrieved chunk is relevant
if it contains one. ``history`` holds earlier turns for follow-up questions (conversation memory tests).
Types: factual, comparison, followup, no_answer.
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "eval" / "qa.jsonl"

ST_DS = "We evaluate on ETTh1, a benchmark of electricity transformer temperature with hourly readings, and on Weather, which has 21 meteorological indicators recorded every 10 minutes."
ST_RES = "On ETTh1 with a horizon of 720 steps, SparseTide reaches an MSE of 0.412 while DLinear reaches 0.440 and Informer reaches 1.038."
LM_RES = "On ETTh1 with a horizon of 720 steps, LagMixer reaches an MSE of 0.425, compared with 0.412 for SparseTide."
RC_RES = "On S2Cite, RetroCite reaches a Recall@10 of 0.63 and an MRR of 0.41."
FD_RES = "On FEMNIST under drift, FedDrift reaches an accuracy of 78.4% and FedAvg reaches 69.3%."
ST_LIM = (
    "SparseTide assumes a stable dominant period, so its accuracy drops on series with changing seasonality."
)
FD_LIM = "FedDrift needs clients to report a drift signal, which leaks some information about their data."

QA = [
    (
        "factual",
        "How much GPU memory does SparseTide save?",
        [],
        ["SparseTide uses 62% less GPU memory than a full-attention Transformer at a horizon of 720 steps."],
        "62% less than a full-attention Transformer at a horizon of 720 steps.",
    ),
    ("factual", "Which datasets is SparseTide evaluated on?", [], [ST_DS], "ETTh1 and Weather."),
    ("factual", "What MSE does SparseTide reach on ETTh1 at a 720-step horizon?", [], [ST_RES], "0.412."),
    (
        "factual",
        "How is the dominant period estimated in SparseTide?",
        [],
        [
            "SparseTide first estimates the dominant period of each input window with a fast Fourier transform."
        ],
        "With a fast Fourier transform on each input window.",
    ),
    (
        "factual",
        "What optimizer and learning rate are used to train LagMixer?",
        [],
        ["We train with the AdamW optimizer at a learning rate of 0.001 for 20 epochs."],
        "AdamW with a learning rate of 0.001.",
    ),
    (
        "factual",
        "How many parameters does LagMixer have?",
        [],
        ["The model has 1.2 million parameters."],
        "1.2 million.",
    ),
    (
        "factual",
        "How much faster does LagMixer train than Autoformer?",
        [],
        ["LagMixer trains 5 times faster than Autoformer on Electricity."],
        "5 times faster on Electricity.",
    ),
    (
        "factual",
        "Why does LagMixer struggle on the Traffic dataset?",
        [],
        ["Its accuracy on Traffic, which has 862 variables, is below that of attention-based models."],
        "Traffic has 862 variables and LagMixer is less accurate than attention-based models there.",
    ),
    (
        "factual",
        "How does RetroCite combine its retrievers?",
        [],
        [
            "RetroCite retrieves 100 candidates with BM25 and 100 with a dense bi-encoder, and merges them with reciprocal rank fusion."
        ],
        "It merges 100 BM25 and 100 dense candidates with reciprocal rank fusion.",
    ),
    ("factual", "What Recall@10 does RetroCite achieve on S2Cite?", [], [RC_RES], "0.63."),
    (
        "factual",
        "What happens to RetroCite's recall if the cross-encoder is removed?",
        [],
        ["Removing the cross-encoder lowers Recall@10 to 0.58."],
        "Recall@10 drops to 0.58.",
    ),
    (
        "factual",
        "How much latency does RetroCite's reranking add?",
        [],
        ["Reranking 50 candidates adds 180 ms of latency per query."],
        "180 ms per query.",
    ),
    (
        "factual",
        "How many notes was ClinNote-BERT pre-trained on?",
        [],
        [
            "ClinNote-BERT continues pre-training BERT-base on 2.1 million de-identified notes for 100,000 steps."
        ],
        "2.1 million de-identified notes.",
    ),
    (
        "factual",
        "What F1 does ClinNote-BERT get on i2b2-2010?",
        [],
        ["On i2b2-2010, ClinNote-BERT reaches an F1 of 89.3 while BioBERT reaches 84.6."],
        "89.3, against 84.6 for BioBERT.",
    ),
    (
        "factual",
        "Why can't ClinNote-BERT be assumed to generalise to other hospitals?",
        [],
        [
            "All pre-training notes come from a single hospital system, so the model may not generalise to other institutions."
        ],
        "All pre-training notes come from a single hospital system.",
    ),
    (
        "factual",
        "How does FedDrift decide that a client has drifted?",
        [],
        [
            "Each client monitors its loss with a sliding window of 20 rounds and signals drift when the loss rises by more than 2 standard deviations."
        ],
        "Its loss rises by more than 2 standard deviations over a 20-round window.",
    ),
    (
        "factual",
        "What is FedDrift's accuracy on FEMNIST under drift?",
        [],
        [FD_RES],
        "78.4%, against 69.3% for FedAvg.",
    ),
    (
        "factual",
        "What does FedDrift cost in communication?",
        [],
        ["FedDrift increases communication cost by 12%."],
        "12% more communication cost.",
    ),
    (
        "comparison",
        "How do SparseTide and LagMixer compare on ETTh1 at a horizon of 720?",
        [],
        [ST_RES, LM_RES],
        "SparseTide reaches an MSE of 0.412 and LagMixer 0.425.",
    ),
    (
        "comparison",
        "Which of the forecasting papers use attention and which do not?",
        [],
        [
            "SparseTide first estimates the dominant period of each input window with a fast Fourier transform.",
            "LagMixer is a lightweight model built only from MLP layers that mix information across time lags and across channels.",
        ],
        "SparseTide uses sparse attention; LagMixer uses only MLP layers.",
    ),
    (
        "comparison",
        "Which papers use a cross-encoder or retrieval, and for what?",
        [],
        ["A cross-encoder trained on 40,000 citation contexts then reranks the top 50."],
        "RetroCite reranks candidates with a cross-encoder.",
    ),
    (
        "comparison",
        "What limitations do SparseTide and FedDrift report?",
        [],
        [ST_LIM, FD_LIM],
        "SparseTide assumes a stable dominant period; FedDrift's drift signal leaks some information and drift was only simulated.",
    ),
    (
        "comparison",
        "Which papers were tested only in a narrow domain or data source?",
        [],
        [
            "RetroCite was trained only on computer science papers and may not transfer to other fields.",
            "All pre-training notes come from a single hospital system, so the model may not generalise to other institutions.",
        ],
        "RetroCite (computer science papers only) and ClinNote-BERT (a single hospital system).",
    ),
    (
        "followup",
        "What dataset does it use?",
        [
            (
                "Which paper proposes a sparse attention model for forecasting?",
                "SparseTide proposes period-aware sparse attention.",
            )
        ],
        [ST_DS],
        "ETTh1 and Weather.",
    ),
    (
        "followup",
        "And what are its limitations?",
        [("How is the dominant period estimated in SparseTide?", "With a fast Fourier transform.")],
        [ST_LIM],
        "It assumes a stable dominant period.",
    ),
    (
        "followup",
        "How does that compare with FedAvg?",
        [("What is FedDrift's accuracy on FEMNIST under drift?", "78.4%.")],
        [FD_RES],
        "FedAvg reaches 69.3%.",
    ),
    (
        "followup",
        "Does it need a lot of parameters?",
        [("Which paper is an all-MLP baseline?", "LagMixer.")],
        ["The model has 1.2 million parameters."],
        "1.2 million parameters.",
    ),
    ("no_answer", "Which paper uses reinforcement learning?", [], [], ""),
    ("no_answer", "What GPU model was used to train SparseTide?", [], [], ""),
    ("no_answer", "What is the license of the RetroCite code?", [], [], ""),
]


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        for i, (qtype, question, history, evidence, answer) in enumerate(QA, start=1):
            fh.write(
                json.dumps(
                    {
                        "id": f"q{i:02d}",
                        "type": qtype,
                        "question": question,
                        "history": [list(t) for t in history],
                        "evidence": evidence,
                        "reference_answer": answer,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"wrote {len(QA)} questions to {OUT}")


if __name__ == "__main__":
    main()
