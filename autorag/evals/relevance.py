"""Map evidence spans onto whatever chunks a trial produced."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

from autorag.evals.metrics import MIN_SPAN_COVERAGE
from autorag.types import Chunk, Span


@dataclass(frozen=True)
class ChunkLocator:
    """Chunks grouped by document, for fast span lookups."""

    chunks: Sequence[Chunk]
    _by_doc: dict[str, list[int]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        by_doc: dict[str, list[int]] = defaultdict(list)
        for index, chunk in enumerate(self.chunks):
            by_doc[chunk.doc_id].append(index)
        object.__setattr__(self, "_by_doc", dict(by_doc))

    def covering(self, span: Span, min_fraction: float = MIN_SPAN_COVERAGE) -> frozenset[int]:
        """Chunks holding at least `min_fraction` of the span.

        When the span is longer than a chunk, a chunk that lies mostly inside
        the span counts too; otherwise long evidence could never be retrieved
        at small chunk sizes.
        """
        span_length = span.end - span.start
        hits = set()
        for index in self._by_doc.get(span.doc_id, ()):
            chunk = self.chunks[index]
            overlap = span.overlap(chunk.doc_id, chunk.start, chunk.end)
            if overlap <= 0:
                continue
            chunk_length = max(1, chunk.end - chunk.start)
            if overlap >= min_fraction * min(span_length, chunk_length):
                hits.add(index)
        return frozenset(hits)

    def coverage(self, evidence: Sequence[Span]) -> tuple[frozenset[int], ...]:
        return tuple(self.covering(span) for span in evidence)
