"""Metric parity with reference implementations and hand-computed values."""

import math

import numpy as np
import pytest
from sklearn.metrics import ndcg_score

from autorag.evals import metrics as m

COVERAGE = [frozenset({2}), frozenset({5, 6})]  # two evidence spans


def test_span_recall_counts_spans_not_chunks():
    assert m.span_recall([2, 9, 9], COVERAGE, k=3) == 0.5
    assert m.span_recall([6, 2], COVERAGE, k=2) == 1.0
    assert m.span_recall([1, 2], COVERAGE, k=1) == 0.0
    assert m.span_recall([1], [], k=1) == 0.0


def test_mrr_and_hit():
    assert m.reciprocal_rank([9, 8, 5], COVERAGE) == pytest.approx(1 / 3)
    assert m.reciprocal_rank([9], COVERAGE) == 0.0
    assert m.hit_at_k([9, 6], COVERAGE, 2) == 1.0
    assert m.hit_at_k([9, 6], COVERAGE, 1) == 0.0


@pytest.mark.parametrize("ranked", [[2, 0, 5, 1, 6], [0, 1, 3, 4, 2], [5, 6, 2, 0, 1]])
def test_ndcg_matches_sklearn(ranked):
    targets = m.relevant(COVERAGE)
    n = 10
    true = np.zeros((1, n))
    true[0, list(targets)] = 1
    # sklearn ranks by score; give retrieved chunks descending scores.
    scores = np.zeros((1, n))
    for rank, chunk in enumerate(ranked):
        scores[0, chunk] = len(ranked) - rank
    expected = ndcg_score(true, scores, k=len(ranked))
    assert m.ndcg_at_k(ranked, COVERAGE, k=len(ranked)) == pytest.approx(expected)


def test_ndcg_hand_computed():
    # Relevant at ranks 1 and 3 of 3 relevant chunks.
    dcg = 1 + 1 / math.log2(4)
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert m.ndcg_at_k([2, 0, 5], COVERAGE, k=3) == pytest.approx(dcg / ideal)


def test_squad_f1_and_exact_match():
    # Example from the SQuAD v1.1 evaluation script semantics.
    assert m.exact_match("The Denver Broncos!", "denver broncos") == 1.0
    assert m.token_f1("Denver Broncos won", "Denver Broncos") == pytest.approx(0.8)
    assert m.token_f1("", "") == 1.0
    assert m.token_f1("abc", "xyz") == 0.0


def test_token_recall_ignores_stopwords():
    assert m.token_recall("Each shard keeps three replicas.", "three replicas") == 1.0
    assert m.token_recall("two replicas", "three replicas") == 0.5


def test_faithfulness():
    context = "Each shard keeps three replicas across zones."
    assert m.faithfulness("Each shard keeps three replicas.", context) == 1.0
    assert m.faithfulness("Shards keep three replicas. Backups run hourly on tape.", context) == 0.5
    assert m.faithfulness("I don't know.", context) == 1.0


def test_summarise_weights_quality_and_aggregates_cost():
    rows = [
        {"answer_correctness": 1.0, "latency_ms": 10, "cost_usd": 0.002, "context_tokens": 100},
        {"answer_correctness": 0.0, "latency_ms": 30, "cost_usd": 0.004, "context_tokens": 300},
    ]
    out = m.summarise(rows, weights=[3.0, 1.0])
    assert out["answer_correctness"] == pytest.approx(0.75)
    assert out["usd_per_1k_queries"] == pytest.approx(3.0)
    assert out["p50_latency_ms"] == pytest.approx(20)
    assert out["context_tokens"] == pytest.approx(200)


def test_direction_helpers():
    assert m.is_better("answer_correctness", 0.8, 0.7)
    assert m.is_better("p95_latency_ms", 100, 200)
    assert m.standard_error([1.0]) == 0.0
    assert m.standard_error([1.0, 3.0]) == pytest.approx(1.0)
