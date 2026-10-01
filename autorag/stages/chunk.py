"""Chunking: split documents into retrievable units.

Every chunk keeps its [start, end) character span in the source document, so
evidence spans can be matched against any chunking a trial proposes.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal

from pydantic import Field

from autorag.stages.base import Stage, StageParams
from autorag.text import count_tokens, sentence_spans, token_spans
from autorag.types import Chunk, Document

CODE_VERSION = "1"

_HEADING_LINE_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$", re.MULTILINE)

CharSpan = tuple[int, int]


class ChunkParams(StageParams):
    strategy: Literal["fixed", "sentence_window", "heading"] = "sentence_window"
    size_tokens: int = Field(default=256, ge=16, le=8192)
    # Fraction of `size_tokens` shared between neighbouring chunks.
    overlap: float = Field(default=0.1, ge=0.0, le=0.9)


def _fixed_windows(text: str, start: int, end: int, size: int, overlap: float) -> list[CharSpan]:
    spans = [(start + s, start + e) for s, e in token_spans(text[start:end])]
    if not spans:
        return []
    step = max(1, round(size * (1.0 - overlap)))
    windows: list[CharSpan] = []
    for i in range(0, len(spans), step):
        window = spans[i : i + size]
        windows.append((window[0][0], window[-1][1]))
        if i + size >= len(spans):
            break
    return windows


def _sentence_windows(text: str, start: int, end: int, size: int, overlap: float) -> list[CharSpan]:
    """Pack whole sentences up to `size` tokens, re-using trailing sentences as overlap."""
    units: list[tuple[int, int, int]] = []
    for s, e in sentence_spans(text[start:end]):
        s, e = start + s, start + e
        n = count_tokens(text[s:e])
        if n > size:
            # A single oversized sentence falls back to token windows.
            for ws, we in _fixed_windows(text, s, e, size, overlap):
                units.append((ws, we, count_tokens(text[ws:we])))
        else:
            units.append((s, e, n))

    windows: list[CharSpan] = []
    i = 0
    while i < len(units):
        j, total = i, 0
        while j < len(units) and (j == i or total + units[j][2] <= size):
            total += units[j][2]
            j += 1
        windows.append((units[i][0], units[j - 1][1]))
        if j >= len(units):
            break
        carried, k = 0, j
        while k - 1 > i and carried + units[k - 1][2] <= overlap * size:
            carried += units[k - 1][2]
            k -= 1
        i = k
    return windows


def _sections(text: str) -> list[tuple[str, int, int]]:
    """(heading path of the ancestors, start, end) for each markdown section."""
    headings = list(_HEADING_LINE_RE.finditer(text))
    if not headings:
        return [("", 0, len(text))]
    sections: list[tuple[str, int, int]] = []
    if text[: headings[0].start()].strip():
        sections.append(("", 0, headings[0].start()))
    stack: list[tuple[int, str]] = []
    for idx, match in enumerate(headings):
        level, title = len(match.group(1)), match.group(2)
        while stack and stack[-1][0] >= level:
            stack.pop()
        path = " > ".join(t for _, t in stack)
        stack.append((level, title))
        section_end = headings[idx + 1].start() if idx + 1 < len(headings) else len(text)
        sections.append((path, match.start(), section_end))
    return sections


def _chunk_document(doc: Document, params: ChunkParams) -> list[tuple[str, int, int]]:
    """(prefix, start, end) triples for one document."""
    text, size, overlap = doc.text, params.size_tokens, params.overlap
    if params.strategy == "fixed":
        return [("", s, e) for s, e in _fixed_windows(text, 0, len(text), size, overlap)]
    if params.strategy == "sentence_window":
        return [("", s, e) for s, e in _sentence_windows(text, 0, len(text), size, overlap)]
    pieces: list[tuple[str, int, int]] = []
    for path, start, end in _sections(text):
        pieces.extend((path, s, e) for s, e in _sentence_windows(text, start, end, size, overlap))
    return pieces


def chunk_documents(documents: Sequence[Document], params: ChunkParams) -> tuple[Chunk, ...]:
    chunks: list[Chunk] = []
    for doc in documents:
        for ordinal, (prefix, start, end) in enumerate(_chunk_document(doc, params)):
            body = doc.text[start:end]
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{ordinal}",
                    doc_id=doc.doc_id,
                    ordinal=ordinal,
                    start=start,
                    end=end,
                    # The heading strategy prepends the ancestor path so a deep
                    # section still says which topic it belongs to.
                    text=f"{prefix}\n{body}" if prefix else body,
                )
            )
    return tuple(chunks)


STAGE: Stage[Sequence[Document], ChunkParams, tuple[Chunk, ...]] = Stage(
    name="chunk", code_version=CODE_VERSION, fn=chunk_documents
)
