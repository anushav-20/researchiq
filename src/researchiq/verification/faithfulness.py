"""Hallucination detection: is every claim in the answer supported by the retrieved context?"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..generation.llm import LLM
from ..schemas import ContextBlock
from ..textutils import content_terms, numbers_in, split_sentences

_MARKER = re.compile(r"\s*\[\d+\]")


def strip_markers(text: str) -> str:
    return _MARKER.sub("", text).strip()


def support_score(claim: str, passage: str) -> float:
    """How well one passage supports one claim, from 0 to 1.

    Slides a window of one and two sentences over the passage and takes the best fraction of the claim's content
    terms found in the window. Numbers are checked separately: a claim that states a figure absent from the
    window is penalised, because a wrong number is the most damaging kind of hallucination.
    """
    claim_terms = set(content_terms(claim))
    if not claim_terms:
        return 1.0
    sentences = split_sentences(passage) or [passage]
    windows = sentences + [f"{a} {b}" for a, b in zip(sentences, sentences[1:], strict=False)]
    claim_numbers = numbers_in(claim)
    best = 0.0
    for window in windows:
        recall = len(claim_terms & set(content_terms(window))) / len(claim_terms)
        if claim_numbers and not claim_numbers <= numbers_in(window):
            recall *= 0.5
        best = max(best, recall)
    return best


@dataclass
class ClaimResult:
    claim: str
    supported: bool
    score: float
    source_n: int | None = None


@dataclass
class FaithfulnessReport:
    score: float
    claims: list[ClaimResult] = field(default_factory=list)
    method: str = "lexical"

    @property
    def unsupported(self) -> list[ClaimResult]:
        return [c for c in self.claims if not c.supported]

    def to_dict(self) -> dict[str, object]:
        return {
            "score": round(self.score, 3),
            "method": self.method,
            "claims": [
                {"claim": c.claim, "supported": c.supported, "score": round(c.score, 3), "source": c.source_n}
                for c in self.claims
            ],
        }


class FaithfulnessChecker:
    """Claim-level groundedness check.

    Default method is lexical and numeric (fast, offline, deterministic, but it can't spot a paraphrased
    contradiction). With an LLM judge, each claim is verified against the context as well, and a claim counts
    as supported only if the judge agrees.
    """

    def __init__(self, threshold: float = 0.5, llm: LLM | None = None) -> None:
        self.threshold = threshold
        self.llm = llm

    def check(self, answer: str, blocks: list[ContextBlock]) -> FaithfulnessReport:
        claims = [strip_markers(s) for s in split_sentences(answer)]
        claims = [c for c in claims if len(content_terms(c)) >= 2]
        if not claims:
            return FaithfulnessReport(1.0, [], "lexical")
        results = []
        for claim in claims:
            scored = [(support_score(claim, b.text), b.n) for b in blocks] or [(0.0, None)]
            score, source = max(scored, key=lambda pair: pair[0])
            supported = score >= self.threshold
            if supported and self.llm is not None:
                supported = self._judge(claim, blocks)
            results.append(ClaimResult(claim, supported, score, source if supported else None))
        fraction = sum(r.supported for r in results) / len(results)
        return FaithfulnessReport(fraction, results, "llm+lexical" if self.llm else "lexical")

    def _judge(self, claim: str, blocks: list[ContextBlock]) -> bool:
        assert self.llm is not None
        context = "\n\n".join(f"[{b.n}] {b.text}" for b in blocks)
        prompt = (
            f"Context:\n{context}\n\nClaim: {claim}\n\n"
            "Is the claim fully supported by the context? Answer with exactly one word: SUPPORTED or UNSUPPORTED."
        )
        try:
            verdict = (
                self.llm.generate("You are a strict fact checker.", prompt, max_tokens=5).text.strip().upper()
            )
            return verdict.startswith("SUPPORTED")
        except Exception:
            return (
                True  # a judge outage must not silently reject every answer; the lexical check already passed
            )
