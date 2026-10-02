"""Tokenisation helpers. Token counts are an approximation of LLM tokens
(word and punctuation pieces), good enough for budgets and chunk sizing."""

from __future__ import annotations

import re
import string
from functools import lru_cache

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
_WORD_RE = re.compile(r"[a-z0-9]+")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s")
_LIST_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_SENTENCE_BREAK_RE = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"')\]]))\s+(?=[\"'(\[]?[A-Z0-9])")
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")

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
        "being",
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
        "may",
        "might",
        "more",
        "most",
        "must",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "shall",
        "should",
        "so",
        "such",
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
        "those",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    ]
)


def token_spans(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in _TOKEN_RE.finditer(text)]


def count_tokens(text: str) -> int:
    return sum(1 for _ in _TOKEN_RE.finditer(text))


@lru_cache(maxsize=1 << 16)
def stem(word: str) -> str:
    """Plural-only stemmer: enough to match 'replicas' with 'replica'."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("sses"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def words(text: str) -> list[str]:
    """Lower-cased, stemmed word tokens for lexical matching."""
    return [stem(w) for w in _WORD_RE.findall(text.lower())]


def content_words(text: str) -> list[str]:
    return [w for w in words(text) if w not in STOPWORDS]


def normalise_answer(text: str) -> str:
    """SQuAD-style normalisation: lower-case, drop punctuation and articles."""
    lowered = text.lower()
    no_punct = "".join(ch if ch not in string.punctuation else " " for ch in lowered)
    return " ".join(_ARTICLES_RE.sub(" ", no_punct).split())


def _block_spans(text: str) -> list[tuple[int, int]]:
    """Paragraph-like blocks: headings and list items stand alone, blank lines split."""
    blocks: list[tuple[int, int]] = []
    start: int | None = None
    offset = 0
    for line in text.splitlines(keepends=True):
        line_start, line_end = offset, offset + len(line)
        offset = line_end
        if not line.strip():
            if start is not None:
                blocks.append((start, line_start))
                start = None
            continue
        if _HEADING_RE.match(line):
            if start is not None:
                blocks.append((start, line_start))
                start = None
            blocks.append((line_start, line_end))
            continue
        if _LIST_RE.match(line) and start is not None:
            blocks.append((start, line_start))
            start = None
        if start is None:
            start = line_start
    if start is not None:
        blocks.append((start, len(text)))
    return blocks


def _trimmed(text: str, start: int, end: int) -> tuple[int, int] | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if end > start else None


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of sentences, never crossing a paragraph or heading."""
    spans: list[tuple[int, int]] = []
    for block_start, block_end in _block_spans(text):
        block = text[block_start:block_end]
        cursor = 0
        for match in _SENTENCE_BREAK_RE.finditer(block):
            span = _trimmed(text, block_start + cursor, block_start + match.start())
            if span:
                spans.append(span)
            cursor = match.end()
        span = _trimmed(text, block_start + cursor, block_end)
        if span:
            spans.append(span)
    return spans


def is_heading(line: str) -> bool:
    return bool(_HEADING_RE.match(line))
