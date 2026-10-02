"""Hard-negative mining from retrieval failures (FR-05).

For each optimisation question the current best pipeline gets wrong, the
top-ranked chunks that are not relevant become negatives. Two filters keep
false negatives out, since a negative that actually answers the question
teaches the model the wrong thing:

* a chunk that overlaps any evidence span at all is never a negative;
* a cross-encoder (the lexical scorer offline) drops negatives that score
  at least `false_negative_ratio` times the positive.

Only the opt split is ever mined. CV and holdout questions must stay unseen
by training, or the guard's estimates stop meaning anything.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from autorag.dsl.compile import PipelineConfig
from autorag.evals.builder import EvalSet
from autorag.log import get_logger
from autorag.optimize.orchestrator import TrialOrchestrator
from autorag.stages.rerank import LEXICAL, Reranker

log = get_logger(__name__)


@dataclass(frozen=True)
class TrainingExample:
    qid: str
    query: str
    positive: str
    negatives: tuple[str, ...]


@dataclass(frozen=True)
class MiningStats:
    questions: int
    failures: int
    examples: int
    negatives: int
    dropped_overlapping: int
    dropped_false_negatives: int


def mine_hard_negatives(
    orchestrator: TrialOrchestrator,
    config: PipelineConfig,
    evalset: EvalSet,
    negatives_per_question: int = 4,
    from_failures: bool = True,
    false_negative_ratio: float = 0.9,
    scorer: Reranker = LEXICAL,
) -> tuple[list[TrainingExample], MiningStats]:
    examples: list[TrainingExample] = []
    failures = dropped_overlap = dropped_false = 0
    for question in evalset.opt:
        chunks, locator, candidates, ranked = orchestrator.ranked_chunks(config, question.question)
        coverage = locator.coverage(question.evidence)
        relevant = frozenset().union(*coverage)
        if not relevant:
            continue  # evidence not reachable under this chunking: nothing to learn from
        first_hit = next((rank for rank, c in enumerate(ranked) if c in relevant), None)
        failed = first_hit is None or first_hit > 0
        failures += failed
        if from_failures and not failed:
            continue

        # The positive is the chunk covering most of the first evidence span.
        span = question.evidence[0]
        positive_id = max(
            coverage[0] or relevant,
            key=lambda c: (span.overlap(chunks[c].doc_id, chunks[c].start, chunks[c].end), -c),
        )
        positive = chunks[positive_id].text
        positive_score = float(scorer.score(question.question, [positive])[0])

        negatives: list[str] = []
        seen: set[int] = set()
        for chunk_id in [*ranked, *candidates]:
            if chunk_id in seen or len(negatives) >= negatives_per_question:
                continue
            seen.add(chunk_id)
            chunk = chunks[chunk_id]
            if chunk_id in relevant or any(
                s.overlap(chunk.doc_id, chunk.start, chunk.end) > 0 for s in question.evidence
            ):
                dropped_overlap += 1
                continue
            if float(scorer.score(question.question, [chunk.text])[0]) >= (
                false_negative_ratio * positive_score
            ):
                dropped_false += 1
                continue
            negatives.append(chunk.text)
        if negatives:
            examples.append(
                TrainingExample(question.qid, question.question, positive, tuple(negatives))
            )

    stats = MiningStats(
        questions=len(evalset.opt),
        failures=failures,
        examples=len(examples),
        negatives=sum(len(e.negatives) for e in examples),
        dropped_overlapping=dropped_overlap,
        dropped_false_negatives=dropped_false,
    )
    log.info("hard_negatives_mined", **vars(stats))
    return examples, stats


def split_examples(
    examples: Sequence[TrainingExample], validation_fraction: float, seed: int
) -> tuple[list[TrainingExample], list[TrainingExample]]:
    """Hold out whole questions for early stopping and the accept/reject decision."""
    shuffled = sorted(examples, key=lambda e: e.qid)
    random.Random(seed).shuffle(shuffled)
    n_val = max(1, round(len(shuffled) * validation_fraction)) if len(shuffled) > 4 else 0
    return shuffled[n_val:], shuffled[:n_val]
