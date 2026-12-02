"""Small, dependency-free text helpers shared by every stage of the pipeline."""

from __future__ import annotations

import math
import re

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "our",
        "should",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "may",
        "must",
        "also",
        "any",
        "each",
        "per",
    ]
)

_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-\$%\.,']*[A-Za-z0-9%]|[A-Za-z0-9]")
_ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "vs.", "approx.", "no.", "inc.", "dr.", "mr.", "ms.", "st.")
_SENT_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[$A-Z0-9])")


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens. Keeps identifiers such as ``POL-HR-014`` and amounts such as ``$600`` whole."""
    tokens = []
    for raw in _WORD.findall(text):
        token = raw.lower().strip(".,'")
        if token:
            tokens.append(token)
    return tokens


def stem(token: str) -> str:
    """A deliberately tiny suffix stemmer (plurals and -ing/-ed). Identifiers and numbers are left alone."""
    if len(token) <= 3 or any(ch.isdigit() for ch in token) or "-" in token:
        return token
    for suffix, replacement in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if token.endswith(suffix) and not token.endswith("ss") and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)] + replacement
    return token


def content_terms(text: str) -> list[str]:
    """Stemmed, stop-word-free terms used for BM25, coverage and support scoring."""
    return [stem(t) for t in tokenize(text) if t not in STOPWORDS]


def split_sentences(text: str) -> list[str]:
    """Split text into sentences without breaking on decimals (``13.6%``) or common abbreviations."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts = _SENT_BOUNDARY.split(text)
    merged: list[str] = []
    for part in parts:
        if merged and merged[-1].lower().endswith(_ABBREVIATIONS):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return [p.strip() for p in merged if p.strip()]


def count_words(text: str) -> int:
    return len(text.split())


def count_tokens(text: str) -> int:
    """Approximate LLM token count (about 4 characters per token). Used for cost and context-size reporting."""
    return max(1, math.ceil(len(text) / 4)) if text else 0


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def numbers_in(text: str) -> set[str]:
    """Numeric literals in the text, normalised (``$1,500`` -> ``1500``, ``13.6%`` -> ``13.6``)."""
    found = set()
    for raw in re.findall(r"\d[\d,]*(?:\.\d+)?", text):
        found.add(raw.replace(",", "").rstrip("."))
    return found
