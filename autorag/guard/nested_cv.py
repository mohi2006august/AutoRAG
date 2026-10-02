"""Model-selection statistics for the overfitting guard (FR-06).

Picking the best of many configs on one eval set is itself a fit: the winner's
score is biased upwards (Cawley & Talbot, 2010). This module estimates that
bias and chooses conservatively:

* fold scores give each candidate a mean and a standard error;
* the one-standard-error rule picks the simplest candidate whose CV mean is
  within one SE of the best;
* nested CV re-runs the selection on K-1 folds and scores the pick on the
  held-out fold, giving an honest estimate of what the selection procedure
  achieves. Its gap to the naive best is the optimism of the search.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from autorag.evals.metrics import standard_error, weighted_mean
from autorag.types import Question

Verdict = Literal["pass", "warn", "fail"]


@dataclass(frozen=True)
class Candidate:
    name: str
    complexity: float
    # Objective on the optimisation split (what the search saw).
    opt_score: float
    # Weighted mean per CV fold.
    fold_scores: tuple[float, ...]

    @property
    def cv_mean(self) -> float:
        return float(np.mean(self.fold_scores)) if self.fold_scores else 0.0

    @property
    def cv_se(self) -> float:
        return standard_error(list(self.fold_scores))

    @property
    def gap(self) -> float:
        """Optimisation score minus CV score: positive means the search over-rated it."""
        return self.opt_score - self.cv_mean


def fold_scores(
    per_question: Mapping[str, float], folds: Sequence[Sequence[Question]]
) -> tuple[float, ...]:
    """Weighted mean score per fold; a question missing from `per_question` counts as 0."""
    return tuple(
        weighted_mean([per_question.get(q.qid, 0.0) for q in fold], [q.weight for q in fold])
        for fold in folds
        if fold
    )


def one_standard_error(candidates: Sequence[Candidate]) -> tuple[Candidate, Candidate]:
    """(chosen, best): the simplest candidate within one SE of the best CV mean."""
    if not candidates:
        raise ValueError("no candidates to choose from")
    best = max(candidates, key=lambda c: (c.cv_mean, -c.complexity, c.name))
    threshold = best.cv_mean - best.cv_se
    eligible = [c for c in candidates if c.cv_mean >= threshold - 1e-12]
    chosen = min(eligible, key=lambda c: (c.complexity, -c.cv_mean, c.name))
    return chosen, best


def simpler_fallback(candidates: Sequence[Candidate], chosen: Candidate) -> Candidate | None:
    """The best-scoring candidate that is strictly simpler than `chosen`.

    It is declared before the holdout is opened, so swapping to it after a
    failed holdout check costs no extra peek.
    """
    simpler = [c for c in candidates if c.complexity < chosen.complexity]
    return max(simpler, key=lambda c: (c.cv_mean, -c.complexity)) if simpler else None


@dataclass(frozen=True)
class NestedCV:
    outer_scores: tuple[float, ...]
    selected: tuple[str, ...]
    naive_best: float

    @property
    def mean(self) -> float:
        return float(np.mean(self.outer_scores)) if self.outer_scores else 0.0

    @property
    def se(self) -> float:
        return standard_error(list(self.outer_scores))

    @property
    def optimism(self) -> float:
        """How much picking the best on all folds overstates the procedure's real score."""
        return self.naive_best - self.mean


def nested_cv(candidates: Sequence[Candidate]) -> NestedCV:
    """Outer loop over folds: select by the 1-SE rule on the other folds, score on this one."""
    if not candidates:
        raise ValueError("no candidates")
    k = len(candidates[0].fold_scores)
    if k < 2 or any(len(c.fold_scores) != k for c in candidates):
        raise ValueError("nested CV needs at least two folds, the same for every candidate")
    outer, selected = [], []
    for held_out in range(k):
        inner = [
            Candidate(
                c.name,
                c.complexity,
                c.opt_score,
                tuple(s for i, s in enumerate(c.fold_scores) if i != held_out),
            )
            for c in candidates
        ]
        chosen, _ = one_standard_error(inner)
        pick = next(c for c in candidates if c.name == chosen.name)
        outer.append(pick.fold_scores[held_out])
        selected.append(pick.name)
    return NestedCV(tuple(outer), tuple(selected), max(c.cv_mean for c in candidates))


def gap_verdict(gap: float, max_gap: float, se: float) -> Verdict:
    """pass: within tolerance. warn: over it, but within two SEs of noise. fail: clearly over."""
    if gap <= max_gap:
        return "pass"
    return "warn" if gap <= max_gap + 2 * se else "fail"
