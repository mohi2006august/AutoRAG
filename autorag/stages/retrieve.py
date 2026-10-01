"""First-stage retrieval: dense, BM25, or a hybrid of the two."""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pydantic import Field, model_validator

from autorag.stages.base import Stage, StageParams
from autorag.stages.index import VectorIndex
from autorag.text import words

CODE_VERSION = "1"
BM25_CODE_VERSION = "1"

_RRF_K = 60


class RetrieveParams(StageParams):
    mode: Literal["dense", "bm25", "hybrid"] = "hybrid"
    # Weight of the dense ranking in a hybrid; (1 - alpha) goes to BM25.
    hybrid_alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    fusion: Literal["weighted", "rrf"] = "weighted"
    top_k: int = Field(default=20, ge=1, le=2000)
    # Candidates fetched from each retriever before fusion. Cached at this
    # depth, then sliced to top_k, so changing top_k alone is a cache hit.
    candidate_depth: int = Field(default=100, ge=1, le=5000)
    bm25_k1: float = Field(default=1.5, ge=0.0, le=5.0)
    bm25_b: float = Field(default=0.75, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _depth_covers_top_k(self) -> RetrieveParams:
        if self.top_k > self.candidate_depth:
            raise ValueError(
                f"top_k ({self.top_k}) cannot exceed candidate_depth ({self.candidate_depth})"
            )
        return self

    def cache_params(self) -> dict[str, Any]:
        """Only the fields that change which candidates come back."""
        key: dict[str, Any] = {"mode": self.mode, "candidate_depth": self.candidate_depth}
        if self.mode == "hybrid":
            key |= {"hybrid_alpha": self.hybrid_alpha, "fusion": self.fusion}
        return key

    def bm25_params(self) -> BM25Params:
        return BM25Params(k1=self.bm25_k1, b=self.bm25_b)


# -- BM25 ----------------------------------------------------------------------


class BM25Params(StageParams):
    k1: float = 1.5
    b: float = 0.75


@dataclass(frozen=True)
class BM25Index:
    """Okapi BM25 over postings lists stored as flat arrays (CSC layout by term)."""

    vocabulary: dict[str, int]
    indptr: np.ndarray
    doc_ids: np.ndarray
    # Per-posting score contribution with idf, tf saturation and length
    # normalisation already folded in, so a query is just a scatter-add.
    impacts: np.ndarray
    size: int

    def scores(self, query: str) -> np.ndarray:
        totals = np.zeros(self.size, dtype=np.float32)
        for term in set(words(query)):
            term_id = self.vocabulary.get(term)
            if term_id is None:
                continue
            lo, hi = self.indptr[term_id], self.indptr[term_id + 1]
            totals[self.doc_ids[lo:hi]] += self.impacts[lo:hi]
        return totals

    def search(self, query: str, k: int) -> tuple[np.ndarray, np.ndarray]:
        scores = self.scores(query)
        matched = np.flatnonzero(scores > 0)
        if matched.size == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        order = matched[np.lexsort((matched, -scores[matched]))][:k]
        return order.astype(np.int64), scores[order]


def build_bm25(texts: Sequence[str], params: BM25Params) -> BM25Index:
    postings: dict[str, list[tuple[int, int]]] = {}
    lengths = np.zeros(len(texts), dtype=np.float32)
    for doc_id, text in enumerate(texts):
        tokens = words(text)
        lengths[doc_id] = len(tokens)
        for term, tf in Counter(tokens).items():
            postings.setdefault(term, []).append((doc_id, tf))

    n_docs = len(texts)
    average = float(lengths.mean()) if n_docs else 0.0
    vocabulary: dict[str, int] = {}
    indptr = [0]
    doc_ids: list[int] = []
    impacts: list[float] = []
    for term in sorted(postings):
        vocabulary[term] = len(vocabulary)
        entries = postings[term]
        idf = math.log(1.0 + (n_docs - len(entries) + 0.5) / (len(entries) + 0.5))
        for doc_id, tf in entries:
            norm = 1.0 - params.b + params.b * (lengths[doc_id] / average if average else 1.0)
            doc_ids.append(doc_id)
            impacts.append(idf * tf * (params.k1 + 1.0) / (tf + params.k1 * norm))
        indptr.append(len(doc_ids))
    return BM25Index(
        vocabulary=vocabulary,
        indptr=np.asarray(indptr, dtype=np.int64),
        doc_ids=np.asarray(doc_ids, dtype=np.int64),
        impacts=np.asarray(impacts, dtype=np.float32),
        size=n_docs,
    )


BM25_STAGE: Stage[Sequence[str], BM25Params, BM25Index] = Stage(
    name="bm25", code_version=BM25_CODE_VERSION, fn=build_bm25
)


# -- fusion --------------------------------------------------------------------


def _minmax(scores: np.ndarray) -> np.ndarray:
    if scores.size == 0:
        return scores
    lo, hi = float(scores.min()), float(scores.max())
    if hi - lo < 1e-12:
        return np.ones_like(scores)
    return (scores - lo) / (hi - lo)


def fuse(
    dense: tuple[np.ndarray, np.ndarray],
    sparse: tuple[np.ndarray, np.ndarray],
    alpha: float,
    method: Literal["weighted", "rrf"],
) -> tuple[np.ndarray, np.ndarray]:
    """Merge two ranked lists. A candidate missing from one list scores 0 there."""
    combined: dict[int, float] = {}
    for (ids, scores), weight in ((dense, alpha), (sparse, 1.0 - alpha)):
        if method == "rrf":
            parts = 1.0 / (_RRF_K + 1.0 + np.arange(len(ids)))
        else:
            parts = _minmax(scores.astype(np.float64))
        for chunk_id, part in zip(ids.tolist(), parts.tolist(), strict=True):
            combined[chunk_id] = combined.get(chunk_id, 0.0) + weight * part
    ranked = sorted(combined.items(), key=lambda item: (-item[1], item[0]))
    ids = np.array([i for i, _ in ranked], dtype=np.int64)
    return ids, np.array([s for _, s in ranked], dtype=np.float32)


# -- stage ---------------------------------------------------------------------


@dataclass(frozen=True)
class RetrieveInputs:
    query: str
    query_vector: np.ndarray | None = None
    dense: VectorIndex | None = None
    sparse: BM25Index | None = None


@dataclass(frozen=True)
class Retrieval:
    """Ranked candidates as indices into the trial's chunk list."""

    ids: tuple[int, ...]
    scores: tuple[float, ...]
    latency_ms: float

    def top(self, k: int) -> Retrieval:
        return Retrieval(self.ids[:k], self.scores[:k], self.latency_ms)


def retrieve(inputs: RetrieveInputs, params: RetrieveParams) -> Retrieval:
    started = time.perf_counter()
    depth = params.candidate_depth
    dense = sparse = None
    if params.mode in ("dense", "hybrid"):
        if inputs.dense is None or inputs.query_vector is None:
            raise ValueError(f"mode={params.mode!r} needs a dense index and a query vector")
        dense = inputs.dense.search(inputs.query_vector, depth)
    if params.mode in ("bm25", "hybrid"):
        if inputs.sparse is None:
            raise ValueError(f"mode={params.mode!r} needs a BM25 index")
        sparse = inputs.sparse.search(inputs.query, depth)

    if dense is not None and sparse is not None:
        ids, scores = fuse(dense, sparse, params.hybrid_alpha, params.fusion)
        ids, scores = ids[:depth], scores[:depth]
    else:
        ids, scores = dense if dense is not None else sparse  # type: ignore[misc]
    return Retrieval(
        ids=tuple(int(i) for i in ids),
        scores=tuple(float(s) for s in scores),
        latency_ms=(time.perf_counter() - started) * 1000.0,
    )


STAGE: Stage[RetrieveInputs, RetrieveParams, Retrieval] = Stage(
    name="retrieve", code_version=CODE_VERSION, fn=retrieve
)
