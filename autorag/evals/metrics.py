"""Retrieval and answer metrics.

Relevance is defined on evidence spans, not chunk ids: for each evidence span
of a question we know which of the trial's chunks cover it. That keeps every
metric comparable across trials that chunk the corpus differently.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence

import numpy as np

from autorag.text import content_words, normalise_answer, sentence_spans

# Direction of every metric the objective or a constraint may name.
MAXIMIZE = frozenset(
    {
        "answer_correctness",
        "judge_score",
        "exact_match",
        "f1",
        "faithfulness",
        "recall_at_k",
        "hit_at_k",
        "context_recall",
        "ndcg_at_10",
        "mrr",
    }
)
MINIMIZE = frozenset({"p50_latency_ms", "p95_latency_ms", "usd_per_1k_queries", "context_tokens"})
KNOWN_METRICS = MAXIMIZE | MINIMIZE

# Fraction of an evidence span a chunk must contain to count as covering it.
MIN_SPAN_COVERAGE = 0.5
# Fraction of an answer sentence's content words that must appear in the
# context for the offline faithfulness check to call it supported.
SUPPORT_THRESHOLD = 0.8

SpanCoverage = Sequence[frozenset[int]]

_ABSTENTIONS = frozenset({normalise_answer("I don't know."), ""})


# -- retrieval -----------------------------------------------------------------


def relevant(coverage: SpanCoverage) -> frozenset[int]:
    return frozenset().union(*coverage) if coverage else frozenset()


def span_recall(ranked: Sequence[int], coverage: SpanCoverage, k: int | None = None) -> float:
    """Fraction of evidence spans covered by at least one of the top-k chunks."""
    if not coverage:
        return 0.0
    top = set(ranked if k is None else ranked[:k])
    return sum(1 for span in coverage if span & top) / len(coverage)


def hit_at_k(ranked: Sequence[int], coverage: SpanCoverage, k: int) -> float:
    return 1.0 if set(ranked[:k]) & relevant(coverage) else 0.0


def reciprocal_rank(ranked: Sequence[int], coverage: SpanCoverage) -> float:
    targets = relevant(coverage)
    for rank, chunk in enumerate(ranked, start=1):
        if chunk in targets:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[int], coverage: SpanCoverage, k: int = 10) -> float:
    """Binary-gain nDCG@k; the ideal ranking puts every relevant chunk first."""
    targets = relevant(coverage)
    if not targets:
        return 0.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, chunk in enumerate(ranked[:k], start=1)
        if chunk in targets
    )
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, len(targets)) + 1))
    return dcg / ideal


# -- answers -------------------------------------------------------------------


def exact_match(prediction: str, gold: str) -> float:
    return float(normalise_answer(prediction) == normalise_answer(gold))


def token_f1(prediction: str, gold: str) -> float:
    """SQuAD token F1 over normalised answers."""
    pred, ref = normalise_answer(prediction).split(), normalise_answer(gold).split()
    if not pred or not ref:
        return float(pred == ref)
    common = sum((Counter(pred) & Counter(ref)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def token_recall(prediction: str, gold: str) -> float:
    """Share of the gold answer's content words present in the prediction."""
    ref = set(content_words(gold)) or set(normalise_answer(gold).split())
    if not ref:
        return 0.0
    pred = set(content_words(prediction)) | set(normalise_answer(prediction).split())
    return len(ref & pred) / len(ref)


def is_abstention(answer: str) -> bool:
    return normalise_answer(answer) in _ABSTENTIONS


def faithfulness(answer: str, context: str) -> float:
    """Fraction of answer sentences whose content words are found in the context.

    An offline proxy for 'every claim is supported by a retrieved passage'; the
    Claude judge replaces it with a claim-level check when configured.
    """
    if is_abstention(answer):
        return 1.0  # makes no claim, so nothing is unsupported
    context_terms = set(content_words(context))
    sentences = [answer[s:e] for s, e in sentence_spans(answer)] or [answer]
    supported = total = 0
    for sentence in sentences:
        terms = set(content_words(sentence))
        if not terms:
            continue
        total += 1
        supported += len(terms & context_terms) / len(terms) >= SUPPORT_THRESHOLD
    return supported / total if total else 1.0


# -- aggregation ---------------------------------------------------------------


def weighted_mean(values: Iterable[float], weights: Iterable[float]) -> float:
    v = np.asarray(list(values), dtype=np.float64)
    w = np.asarray(list(weights), dtype=np.float64)
    if v.size == 0 or w.sum() <= 0:
        return 0.0
    return float((v * w).sum() / w.sum())


def percentile(values: Iterable[float], q: float) -> float:
    v = np.asarray(list(values), dtype=np.float64)
    return float(np.percentile(v, q)) if v.size else 0.0


def standard_error(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    return float(np.std(values, ddof=1) / math.sqrt(len(values)))


def is_better(metric: str, candidate: float, incumbent: float) -> bool:
    return candidate > incumbent if metric in MAXIMIZE else candidate < incumbent


def summarise(rows: Sequence[Mapping[str, float]], weights: Sequence[float]) -> dict[str, float]:
    """Weighted means of per-question quality metrics plus latency/cost aggregates."""
    if not rows:
        return {}
    out: dict[str, float] = {}
    quality = sorted({k for row in rows for k in row} & MAXIMIZE)
    for name in quality:
        out[name] = weighted_mean((row.get(name, 0.0) for row in rows), weights)
    latencies = [row.get("latency_ms", 0.0) for row in rows]
    out["p50_latency_ms"] = percentile(latencies, 50)
    out["p95_latency_ms"] = percentile(latencies, 95)
    out["usd_per_1k_queries"] = 1000.0 * float(np.mean([row.get("cost_usd", 0.0) for row in rows]))
    out["context_tokens"] = float(np.mean([row.get("context_tokens", 0.0) for row in rows]))
    return out
