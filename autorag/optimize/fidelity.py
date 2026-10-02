"""Multi-fidelity schedule (FR-03) and eval-set rotation (FR-06).

Fidelity is the number of optimisation questions a trial is scored on.
Hyperband starts many trials on a small subset and promotes the top 1/eta to
larger ones: 50 -> 150 -> 500 by default, ending at the full opt split.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Sequence

from autorag.types import Question


def rungs(n_questions: int, min_questions: int, eta: int) -> list[int]:
    """Question counts at which a trial reports, ending with the full set.

    On a small opt split the first rung shrinks so there are still several
    rungs to prune at, rather than collapsing to a single full evaluation.
    """
    if n_questions <= 0:
        raise ValueError("the opt split is empty")
    first = min_questions
    if n_questions < min_questions * eta:
        first = max(5, math.ceil(n_questions / eta**2))
    first = min(first, n_questions)
    steps: list[int] = []
    size = first
    while size < n_questions:
        steps.append(size)
        size *= eta
    steps.append(n_questions)
    # Drop a rung that sits right below the full set; it would prune on noise.
    if len(steps) > 2 and steps[-1] - steps[-2] < 0.25 * steps[-2]:
        del steps[-2]
    return steps


def stratified_order(questions: Sequence[Question], seed: int) -> list[Question]:
    """A shuffled order whose every prefix keeps roughly the full set's stratum mix."""
    rng = random.Random(seed)
    by_stratum: dict[str, list[Question]] = defaultdict(list)
    for question in sorted(questions, key=lambda q: q.qid):
        by_stratum[question.stratum].append(question)
    for bucket in by_stratum.values():
        rng.shuffle(bucket)
    total = len(questions)
    # Deal from each stratum in proportion to its size (largest deficit first).
    taken = {name: 0 for name in by_stratum}
    order: list[Question] = []
    while len(order) < total:
        position = len(order) + 1
        name = max(
            (s for s in by_stratum if taken[s] < len(by_stratum[s])),
            key=lambda s: (position * len(by_stratum[s]) / total - taken[s], s),
        )
        order.append(by_stratum[name][taken[name]])
        taken[name] += 1
    return order


def rotation_epoch(trial_number: int, rotate_every: int) -> int:
    """Which low-fidelity subset a trial uses. Rotating it keeps the search from
    over-fitting the same small sample of questions."""
    return trial_number // rotate_every if rotate_every > 0 else 0
