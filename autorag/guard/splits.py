"""Opt / CV / holdout splits (FR-06).

Splits are stratified by (source, question type, difficulty) so each split
sees the same mix, and group-aware: every question built from the same
passage shares a group and lands in the same split. Otherwise a paraphrase in
the holdout would be answered by its twin in the optimisation set, which hides
overfitting behind inflated scores.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from autorag.dsl.schema import SplitSpec
from autorag.log import get_logger
from autorag.types import Question

log = get_logger(__name__)

SPLIT_NAMES = ("opt", "cv", "holdout")


@dataclass(frozen=True)
class Splits:
    opt: tuple[Question, ...]
    # Every CV question carries its fold number.
    cv: tuple[Question, ...]
    holdout: tuple[Question, ...]

    def folds(self) -> list[tuple[Question, ...]]:
        n = 1 + max((q.fold or 0) for q in self.cv) if self.cv else 0
        return [tuple(q for q in self.cv if q.fold == k) for k in range(n)]

    def sizes(self) -> dict[str, int]:
        return {"opt": len(self.opt), "cv": len(self.cv), "holdout": len(self.holdout)}


def _groups(questions: Sequence[Question]) -> dict[str, list[Question]]:
    groups: dict[str, list[Question]] = defaultdict(list)
    for question in sorted(questions, key=lambda q: q.qid):
        groups[question.group].append(question)
    return groups


def _stratum(group: Sequence[Question]) -> str:
    return Counter(q.stratum for q in group).most_common(1)[0][0]


def make_splits(
    questions: Sequence[Question], fractions: SplitSpec, folds: int, seed: int
) -> Splits:
    """Assign whole groups to splits, keeping every stratum close to the target fractions."""
    if len({q.qid for q in questions}) != len(questions):
        raise ValueError("question ids must be unique")
    rng = random.Random(seed)
    targets = {"opt": fractions.opt, "cv": fractions.cv, "holdout": fractions.holdout}

    by_stratum: dict[str, list[list[Question]]] = defaultdict(list)
    for group in _groups(questions).values():
        by_stratum[_stratum(group)].append(group)

    assigned: dict[str, list[list[Question]]] = {name: [] for name in SPLIT_NAMES}
    global_counts = Counter({name: 0 for name in SPLIT_NAMES})
    for stratum in sorted(by_stratum):
        groups = by_stratum[stratum]
        rng.shuffle(groups)
        local = Counter({name: 0 for name in SPLIT_NAMES})
        for group in groups:
            local_total = sum(local.values()) + len(group)
            global_total = sum(global_counts.values()) + len(group)

            # Fill whichever split is furthest below its target, within the
            # stratum first and across the whole set second. Ties go to the
            # split with the larger target.
            deficits = {
                name: (
                    targets[name] * local_total
                    - local[name]
                    + 0.5 * (targets[name] * global_total - global_counts[name]),
                    targets[name],
                )
                for name in SPLIT_NAMES
            }
            chosen = max(SPLIT_NAMES, key=deficits.__getitem__)
            assigned[chosen].append(group)
            local[chosen] += len(group)
            global_counts[chosen] += len(group)

    # CV folds: deal groups round-robin by stratum so folds share the same mix.
    cv_groups = sorted(assigned["cv"], key=lambda g: (_stratum(g), g[0].qid))
    cv: list[Question] = []
    fold_sizes = [0] * folds
    for group in cv_groups:
        fold = min(range(folds), key=lambda k: (fold_sizes[k], k))
        fold_sizes[fold] += len(group)
        cv.extend(q.model_copy(update={"fold": fold}) for q in group)

    def flatten(name: str) -> tuple[Question, ...]:
        return tuple(sorted((q for g in assigned[name] for q in g), key=lambda q: q.qid))

    splits = Splits(
        opt=flatten("opt"),
        cv=tuple(sorted(cv, key=lambda q: q.qid)),
        holdout=flatten("holdout"),
    )
    if any(size == 0 for size in fold_sizes) or not splits.holdout or not splits.opt:
        log.warning("small_splits", sizes=splits.sizes(), folds=fold_sizes)
    return splits


def leaked_groups(splits: Splits) -> set[str]:
    """Groups that appear in more than one split (should always be empty)."""
    seen: dict[str, set[str]] = defaultdict(set)
    for name in SPLIT_NAMES:
        for question in getattr(splits, name):
            seen[question.group].add(name)
    return {group for group, names in seen.items() if len(names) > 1}
