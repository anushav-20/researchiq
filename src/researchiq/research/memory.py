"""Conversation memory: follow-up questions ("What dataset does it use?") resolved against earlier turns."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_PRONOUN = re.compile(
    r"\b(it|its|they|their|them|that|this|those|these|the paper|the model|the method)\b", re.I
)
_FOLLOW_UP = re.compile(r"^(and|also|what about|how about|so|but)\b", re.I)


@dataclass
class Turn:
    question: str
    answer: str
    paper_ids: list[str] = field(default_factory=list)


def short_name(title: str) -> str:
    """The method name in a title such as 'SparseTide: Period-Aware ...' -> 'SparseTide'."""
    return title.split(":")[0].strip()


def mentioned_papers(question: str, titles: dict[str, str]) -> list[str]:
    """Paper ids whose short name appears in the question (case-insensitive, whole word)."""
    found = []
    for doc_id, title in titles.items():
        name = short_name(title)
        if name and re.search(rf"\b{re.escape(name)}\b", question, re.I):
            found.append(doc_id)
    return found


class ConversationMemory:
    """Keeps the last few turns and the papers the last answer was about.

    A question counts as a follow-up if it has at most four words, starts with "and"/"also", or uses a pronoun. A follow-up is
    expanded with the previous question and, if it names no paper itself, scoped to the papers cited last time.
    """

    def __init__(self, max_turns: int = 6) -> None:
        self.max_turns = max_turns
        self.turns: list[Turn] = []

    def add(self, question: str, answer: str, paper_ids: list[str] | None = None) -> None:
        self.turns.append(Turn(question, answer, paper_ids or []))
        self.turns = self.turns[-self.max_turns :]

    def history(self) -> list[tuple[str, str]]:
        return [(t.question, t.answer) for t in self.turns]

    def clear(self) -> None:
        self.turns = []

    def is_follow_up(self, question: str) -> bool:
        q = question.strip()
        return bool(self.turns) and (
            len(q.split()) <= 4 or bool(_FOLLOW_UP.match(q)) or bool(_PRONOUN.search(q))
        )

    def resolve(self, question: str, titles: dict[str, str]) -> tuple[str, list[str] | None]:
        """Return ``(standalone_question, paper_ids_to_search or None)``."""
        named = mentioned_papers(question, titles)
        if named:
            return question, named
        if self.is_follow_up(question):
            last = self.turns[-1]
            return f"{question} (context: {last.question})", (last.paper_ids or None)
        return question, None
