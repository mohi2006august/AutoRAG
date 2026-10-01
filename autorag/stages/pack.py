"""Context packing: choose, compress and order passages inside a token budget (FR-07).

Context is a budget, not a bucket: every token costs money and latency and can
dilute the evidence, so top-k, compression and ordering are all searchable.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import Field

from autorag.stages.base import Stage, StageParams
from autorag.text import content_words, count_tokens, sentence_spans, token_spans, words

CODE_VERSION = "1"


class PackParams(StageParams):
    # `edges_first` puts the strongest passages at the start and end of the
    # prompt, where models attend most reliably (lost-in-the-middle).
    order: Literal["score", "edges_first"] = "score"
    budget_tokens: int = Field(default=2000, ge=32, le=400_000)
    compression: Literal["none", "extractive"] = "none"
    # Fraction of each passage's sentences kept by extractive compression.
    compression_keep: float = Field(default=0.5, gt=0.0, le=1.0)


@dataclass(frozen=True)
class Passage:
    """A candidate for the context, best first."""

    index: int
    text: str
    title: str = ""


@dataclass(frozen=True)
class PackInputs:
    query: str
    passages: Sequence[Passage]


@dataclass(frozen=True)
class PackedContext:
    text: str
    # Chunk indices in prompt order.
    chunk_indices: tuple[int, ...]
    tokens: int
    dropped: int
    latency_ms: float


def compress(query: str, text: str, keep: float) -> str:
    """Keep the sentences that overlap the query most, in their original order."""
    spans = sentence_spans(text)
    if len(spans) <= 1:
        return text
    query_terms = set(content_words(query))
    scored = []
    for position, (start, end) in enumerate(spans):
        sentence_terms = set(words(text[start:end]))
        scored.append((len(query_terms & sentence_terms), -position))
    quota = max(1, math.ceil(keep * len(spans)))
    chosen = sorted(sorted(range(len(spans)), key=lambda i: scored[i], reverse=True)[:quota])
    return " ".join(text[spans[i][0] : spans[i][1]] for i in chosen)


def truncate(text: str, max_tokens: int) -> str:
    spans = token_spans(text)
    if len(spans) <= max_tokens:
        return text
    return text[: spans[max_tokens - 1][1]] if max_tokens > 0 else ""


def edges_first(items: Sequence[int]) -> list[int]:
    """[r0, r1, r2, r3, r4] -> [r0, r2, r4, r3, r1]: best at both ends, weakest in the middle."""
    return list(items[0::2]) + list(items[1::2])[::-1]


def _block(number: int, title: str, body: str) -> str:
    header = f"[{number}] {title}" if title else f"[{number}]"
    return f"{header}\n{body}"


def pack(inputs: PackInputs, params: PackParams) -> PackedContext:
    started = time.perf_counter()
    chosen: list[tuple[Passage, str, int]] = []
    used = 0
    for number, passage in enumerate(inputs.passages, start=1):
        body = passage.text
        if params.compression == "extractive":
            body = compress(inputs.query, body, params.compression_keep)
        cost = count_tokens(_block(number, passage.title, body))
        if used + cost > params.budget_tokens:
            if chosen:
                # Keep scanning: a shorter, lower-ranked passage may still fit.
                continue
            # Never return an empty context: clip the best passage to the budget.
            overhead = count_tokens(_block(number, passage.title, ""))
            body = truncate(body, max(1, params.budget_tokens - overhead))
            cost = count_tokens(_block(number, passage.title, body))
        chosen.append((passage, body, cost))
        used += cost

    positions = list(range(len(chosen)))
    if params.order == "edges_first":
        positions = edges_first(positions)
    blocks = [
        _block(number, chosen[rank][0].title, chosen[rank][1])
        for number, rank in enumerate(positions, start=1)
    ]
    text = "\n\n".join(blocks)
    return PackedContext(
        text=text,
        chunk_indices=tuple(chosen[rank][0].index for rank in positions),
        tokens=count_tokens(text),
        dropped=len(inputs.passages) - len(chosen),
        latency_ms=(time.perf_counter() - started) * 1000.0,
    )


STAGE: Stage[PackInputs, PackParams, PackedContext] = Stage(
    name="pack", code_version=CODE_VERSION, fn=pack
)
