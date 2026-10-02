"""Several judges at once, with agreement and calibration checks.

Optimising against a single LLM judge risks optimising its quirks. The panel
averages several judges, reports how well they agree, and can be calibrated
against a human-labelled subset.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, ConfigDict

from autorag.evals.judges.base import Judge, Judgement
from autorag.evals.judges.claude import ClaudeJudge
from autorag.evals.judges.offline import LexicalJudge, SemanticJudge
from autorag.llm import LLMClient, is_claude_model

# Pairwise correlation below this means the judges disagree about what is correct.
MIN_AGREEMENT = 0.5


def load_judge(name: str, client: LLMClient | None = None) -> Judge:
    if name == "lexical":
        return LexicalJudge()
    if name == "semantic":
        return SemanticJudge()
    if is_claude_model(name):
        return ClaudeJudge(name, client)
    raise ValueError(f"unknown judge {name!r}; use 'lexical', 'semantic' or a Claude model id")


@dataclass(frozen=True)
class PairAgreement:
    left: str
    right: str
    pearson: float
    mean_abs_diff: float
    n: int


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        # Constant scores: agreement is perfect only if they are identical.
        return 1.0 if np.allclose(a, b) else 0.0
    return float(np.corrcoef(a, b)[0, 1])


def agreement(scores: dict[str, Sequence[float]]) -> list[PairAgreement]:
    """Pairwise agreement between judges scored on the same items."""
    pairs = []
    for left, right in itertools.combinations(sorted(scores), 2):
        a = np.asarray(scores[left], dtype=np.float64)
        b = np.asarray(scores[right], dtype=np.float64)
        pairs.append(
            PairAgreement(left, right, _pearson(a, b), float(np.mean(np.abs(a - b))), int(a.size))
        )
    return pairs


def disagreements(pairs: Sequence[PairAgreement], threshold: float = MIN_AGREEMENT) -> list[str]:
    return [
        f"{p.left} vs {p.right}: r={p.pearson:.2f} over {p.n} answers"
        for p in pairs
        if p.pearson < threshold
    ]


class LabelledAnswer(BaseModel):
    """A human grade for one answer, used to calibrate the judges."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question: str
    gold: str
    prediction: str
    context: str = ""
    human_score: float


@dataclass(frozen=True)
class Calibration:
    judge: str
    n: int
    pearson: float
    mean_abs_error: float
    bias: float  # mean(judge - human): positive means the judge is lenient


class JudgePanel:
    def __init__(self, judges: Sequence[Judge]) -> None:
        if not judges:
            raise ValueError("a judge panel needs at least one judge")
        self.judges = tuple(judges)

    @classmethod
    def from_names(cls, names: Sequence[str], client: LLMClient | None = None) -> JudgePanel:
        return cls([load_judge(name, client) for name in names])

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(j.name for j in self.judges)

    def judge_all(self, question: str, gold: str, prediction: str, context: str) -> list[Judgement]:
        return [j.judge(question, gold, prediction, context) for j in self.judges]

    @staticmethod
    def combine(judgements: Sequence[Judgement]) -> tuple[float, float | None]:
        """Mean correctness, and mean faithfulness over the judges that grade it."""
        score = float(np.mean([j.score for j in judgements]))
        faithful = [j.faithfulness for j in judgements if j.faithfulness is not None]
        return score, float(np.mean(faithful)) if faithful else None

    def calibrate(self, labelled: Sequence[LabelledAnswer]) -> list[Calibration]:
        human = np.asarray([item.human_score for item in labelled], dtype=np.float64)
        reports = []
        for judge in self.judges:
            scores = np.asarray(
                [judge.judge(i.question, i.gold, i.prediction, i.context).score for i in labelled],
                dtype=np.float64,
            )
            reports.append(
                Calibration(
                    judge=judge.name,
                    n=len(labelled),
                    pearson=_pearson(scores, human),
                    mean_abs_error=float(np.mean(np.abs(scores - human))) if len(labelled) else 0.0,
                    bias=float(np.mean(scores - human)) if len(labelled) else 0.0,
                )
            )
        return reports
