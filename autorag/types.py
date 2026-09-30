"""Core data types shared by every stage."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Source = Literal["synthetic", "human"]
QuestionType = Literal["factoid", "paraphrase", "multi_hop"]
Difficulty = Literal["easy", "medium", "hard"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Span(_Frozen):
    """A character range inside one document. Evidence is stored this way so
    relevance stays well defined no matter how a trial chunks the corpus."""

    doc_id: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)

    def overlap(self, doc_id: str, start: int, end: int) -> int:
        if doc_id != self.doc_id:
            return 0
        return max(0, min(self.end, end) - max(self.start, start))


class Document(_Frozen):
    doc_id: str
    text: str
    title: str = ""


class Chunk(_Frozen):
    chunk_id: str
    doc_id: str
    ordinal: int
    start: int
    end: int
    # What gets embedded and packed. May carry a heading prefix that is not
    # part of the [start, end) body span.
    text: str


class Question(_Frozen):
    qid: str
    question: str
    answer: str
    evidence: tuple[Span, ...]
    source: Source = "synthetic"
    qtype: QuestionType = "factoid"
    difficulty: Difficulty = "medium"
    weight: float = Field(default=1.0, gt=0)
    fold: int | None = None

    @property
    def stratum(self) -> str:
        return f"{self.source}|{self.qtype}|{self.difficulty}"

    @property
    def group(self) -> str:
        """Questions built from the same passage share a group and must never
        be split across opt / CV / holdout, or paraphrases leak the answer."""
        first = min(self.evidence, key=lambda s: (s.doc_id, s.start))
        return f"{first.doc_id}:{first.start}"
