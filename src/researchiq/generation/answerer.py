from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

from ..schemas import ContextBlock
from ..textutils import content_terms, count_tokens, split_sentences
from .llm import LLM

SYSTEM_PROMPT = (
    "You are ResearchIQ, an assistant that answers questions about research papers.\n"
    "Rules:\n"
    "1. Use ONLY the numbered excerpts. Never use outside knowledge about the papers.\n"
    "2. After every sentence, cite the excerpts that support it, like [1] or [2][3].\n"
    "3. If the excerpts do not contain the answer, reply exactly: I could not find this in the uploaded papers.\n"
    "4. Say which paper each fact comes from when several papers are involved, and compare them explicitly.\n"
    "5. Quote numbers, metrics and dataset names exactly as written. Do not guess. Be concise."
)

NO_ANSWER = "I could not find this in the uploaded papers."


@dataclass
class GeneratedAnswer:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = "extractive"


def build_prompt(
    question: str, blocks: list[ContextBlock], history: list[tuple[str, str]] | None = None
) -> str:
    context = "\n\n".join(
        f"[{b.n}] ({b.chunk.doc_name} > {b.chunk.section or 'document'}"
        f"{f', page {b.chunk.page}' if b.chunk.page else ''})\n{b.text}"
        for b in blocks
    )
    turns = ""
    if history:
        turns = (
            "Previous conversation:\n"
            + "\n".join(f"User: {q}\nAssistant: {a}" for q, a in history[-3:])
            + "\n\n"
        )
    return f"{turns}Excerpts:\n{context}\n\nQuestion: {question}\n\nAnswer:"


class Answerer(ABC):
    @abstractmethod
    def answer(
        self, question: str, blocks: list[ContextBlock], history: list[tuple[str, str]] | None = None
    ) -> GeneratedAnswer: ...


class LLMAnswerer(Answerer):
    def __init__(self, llm: LLM, max_tokens: int = 600) -> None:
        self.llm = llm
        self.max_tokens = max_tokens

    def answer(
        self, question: str, blocks: list[ContextBlock], history: list[tuple[str, str]] | None = None
    ) -> GeneratedAnswer:
        if not blocks:
            return GeneratedAnswer(NO_ANSWER, model=self.llm.name)
        response = self.llm.generate(SYSTEM_PROMPT, build_prompt(question, blocks, history), self.max_tokens)
        return GeneratedAnswer(
            response.text.strip(),
            response.input_tokens,
            response.output_tokens,
            response.model or self.llm.name,
        )


class ExtractiveAnswerer(Answerer):
    """Offline answerer: returns the context sentences that best match the question, each with its citation.

    It cannot hallucinate (every sentence is copied from the context) but it also can't synthesise or
    compare. It is what makes the whole pipeline runnable, testable and measurable without an API key.
    """

    def __init__(
        self, max_sentences: int = 6, relative_cutoff: float = 0.6, idf: Callable[[str], float] | None = None
    ) -> None:
        self.max_sentences = max_sentences
        self.relative_cutoff = relative_cutoff
        self._idf = idf or (lambda term: 1.0)

    def answer(
        self, question: str, blocks: list[ContextBlock], history: list[tuple[str, str]] | None = None
    ) -> GeneratedAnswer:
        q_terms = set(content_terms(question))
        scored: list[tuple[float, int, int, str, int]] = []
        for b_index, block in enumerate(blocks):
            for s_index, sentence in enumerate(split_sentences(block.text)):
                # the section heading counts as part of every sentence in it ("Limitations" matches a question about limitations)
                s_terms = set(content_terms(sentence)) | set(content_terms(block.chunk.section))
                if not s_terms or not q_terms:
                    continue
                shared = sum(self._idf(t) for t in q_terms & s_terms)
                # idf-weighted query coverage, with a mild length normalisation so short exact sentences win ties
                score = (
                    shared
                    / (sum(self._idf(t) for t in q_terms) or 1.0)
                    / math.sqrt(math.log(2 + len(s_terms)))
                )
                scored.append((score, b_index, s_index, sentence, block.n))
        if not scored:
            return GeneratedAnswer(NO_ANSWER)
        best = max(s[0] for s in scored)
        if best <= 0:
            return GeneratedAnswer(NO_ANSWER)
        chosen = sorted((s for s in scored if s[0] >= self.relative_cutoff * best), key=lambda s: -s[0])[
            : self.max_sentences
        ]
        chosen.sort(key=lambda s: (s[1], s[2]))
        text = " ".join(f"{sentence} [{n}]" for _, _, _, sentence, n in chosen)
        return GeneratedAnswer(
            text,
            input_tokens=count_tokens(question) + sum(count_tokens(b.text) for b in blocks),
            output_tokens=count_tokens(text),
        )
