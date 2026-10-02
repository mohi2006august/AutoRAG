"""Judge protocol: score a predicted answer against the gold answer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Judgement:
    judge: str
    # Answer correctness in [0, 1].
    score: float
    # Share of the answer supported by the context, when the judge checks it.
    faithfulness: float | None = None
    rationale: str = ""
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0


class Judge(Protocol):
    name: str

    @property
    def fingerprint(self) -> str:
        """Changes whenever the judge's behaviour changes; part of its cache key."""
        ...

    def judge(self, question: str, gold: str, prediction: str, context: str) -> Judgement: ...
