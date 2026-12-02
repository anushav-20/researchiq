"""Render experiment results as Markdown tables."""

from __future__ import annotations

from typing import Any

COLS = [
    ("recall@1", "R@1"),
    ("recall@3", "R@3"),
    ("recall@5", "R@5"),
    ("recall@10", "R@10"),
    ("mrr", "MRR"),
    ("ndcg@10", "NDCG@10"),
]


def _table(headers: list[str], rows: list[list[str]]) -> str:
    out = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(headers) - 1)) + " |",
    ]
    return "\n".join(out + ["| " + " | ".join(r) + " |" for r in rows])


def _ci(run: dict[str, Any], key: str) -> str:
    lo, hi = run["ci"].get(key, (None, None))
    return f"{run['metrics'][key]:.3f}" + ("" if lo is None else f" ({lo:.2f}-{hi:.2f})")


def retrieval_table(runs: list[dict[str, Any]]) -> str:
    rows = [
        [r["name"], str(r["extra"].get("n", ""))]
        + [f"{r['metrics'][k]:.3f}" for k, _ in COLS]
        + [f"{r['latency_ms']['p50']:.1f}"]
        for r in runs
    ]
    ci_rows = [[r["name"], _ci(r, "recall@5"), _ci(r, "mrr")] for r in runs]
    return (
        _table(["Configuration", "n"] + [label for _, label in COLS] + ["p50 ms"], rows)
        + "\n\n"
        + _table(["Configuration", "Recall@5 (95% CI)", "MRR (95% CI)"], ci_rows)
    )


def render_report(results: dict[str, Any]) -> str:
    runs = results["runs"]
    group = lambda g: [r for r in runs if r["group"] == g]  # noqa: E731
    env = results["environment"]
    parts = ["## Environment\n", _table(["Setting", "Value"], [[k, f"`{v}`"] for k, v in env.items()])]
    chunk_rows = [
        [r["name"], str(r["extra"]["chunks"]), f"{r['extra']['mean_chunk_chars']:.0f}"]
        for r in group("R3 chunk size")
    ]
    for title, g in (
        ("R1. Embedding model (semantic search only)", "R1 embedding"),
        ("R2. Retrieval configuration", "R2 retrieval"),
        ("R3. Chunk size", "R3 chunk size"),
        ("R4. Scoping to named papers", "R4 scoping"),
        ("R5. Conversation memory", "R5 memory"),
    ):
        parts += [f"\n## {title}\n", retrieval_table(group(g))]
        if g == "R3 chunk size":
            parts += ["\n", _table(["Chunk size", "Chunks", "Mean chars"], chunk_rows)]
    for r in group("R6 hallucination"):
        e = r["extra"]
        parts += [
            "\n## R6. Hallucination detection\n",
            _table(
                ["Measure", "Rate (95% CI)", "n"],
                [
                    [
                        "Faithful claims wrongly flagged",
                        _ci(r, "false_flag_rate_faithful"),
                        str(e["n_faithful"]),
                    ],
                    [
                        "Claims with a changed number detected",
                        _ci(r, "detect_number_change"),
                        str(e["n_number_change"]),
                    ],
                    [
                        "Claims from another paper detected",
                        _ci(r, "detect_wrong_source_claim"),
                        str(e["n_wrong_source"]),
                    ],
                ],
            ),
        ]
    for r in group("R7 end-to-end"):
        m = r["metrics"]
        parts += [
            "\n## R7. End to end\n",
            _table(
                ["Measure", "Value"],
                [[k, f"{v:.3f}"] for k, v in m.items()]
                + [
                    ["latency p50 ms", f"{r['latency_ms']['p50']:.1f}"],
                    ["latency p95 ms", f"{r['latency_ms']['p95']:.1f}"],
                ],
            ),
        ]
    return "\n".join(parts) + "\n"
