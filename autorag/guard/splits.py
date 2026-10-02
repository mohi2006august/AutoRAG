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


def _labels(question: Question) -> tuple[str, ...]:
    """Every marginal a split should mirror, not just the fine-grained stratum."""
    return (
        "all",
        f"source={question.source}",
        f"type={question.qtype}",
        f"difficulty={question.difficulty}",
        f"stratum={question.stratum}",
    )


def _assign(
    groups: Sequence[list[Question]], targets: dict[str, float], rng: random.Random
) -> dict[str, list[list[Question]]]:
    """Multi-label iterative stratification over whole groups.

    Each group goes to the bin whose share of the group's labels is furthest
    below target, averaged over the labels. Fine strata are tiny, so balancing
    them alone lets the coarse marginals (e.g. human vs synthetic) drift; every
    label counts equally here. Rare strata are placed first while every bin is
    still flexible.
    """
    order = list(groups)
    rng.shuffle(order)
    rarity = Counter(_stratum(g) for g in order)
    order.sort(key=lambda g: rarity[_stratum(g)])  # stable: keeps the shuffle within ties

    totals: Counter[str] = Counter()
    counts = {name: Counter() for name in targets}
    assigned: dict[str, list[list[Question]]] = {name: [] for name in targets}
    for group in order:
        labels = Counter(label for q in group for label in _labels(q))
        scores = {
            name: (
                sum(
                    (target * (totals[label] + n) - counts[name][label]) / (totals[label] + n)
                    for label, n in labels.items()
                ),
                target,
            )
            for name, target in targets.items()
        }
        chosen = max(targets, key=scores.__getitem__)
        assigned[chosen].append(group)
        for label, n in labels.items():
            totals[label] += n
            counts[chosen][label] += n
    return assigned


def make_splits(
    questions: Sequence[Question], fractions: SplitSpec, folds: int, seed: int
) -> Splits:
    """Assign whole groups to splits, keeping every marginal close to the target fractions."""
    if len({q.qid for q in questions}) != len(questions):
        raise ValueError("question ids must be unique")
    rng = random.Random(seed)
    targets = {"opt": fractions.opt, "cv": fractions.cv, "holdout": fractions.holdout}
    assigned = _assign(list(_groups(questions).values()), targets, rng)

    # CV folds get the same treatment with equal targets, so folds share the mix.
    by_fold = _assign(assigned["cv"], {str(k): 1.0 / folds for k in range(folds)}, rng)
    cv: list[Question] = []
    fold_sizes = [0] * folds
    for fold in range(folds):
        for group in by_fold[str(fold)]:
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
