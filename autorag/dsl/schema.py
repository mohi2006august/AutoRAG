"""The pipeline.yaml schema (FR-01).

    stages:            per-stage parameters: a fixed value or a typed search space
    objective:         metric to maximise plus hard constraints
    corpus / evalset / optimizer / guard / finetune / budget / judges / baseline

Relative paths are resolved against the directory of the YAML file.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, model_validator

from autorag.dsl.search_spaces import ParamSpec, Scalar
from autorag.evals.metrics import KNOWN_METRICS, MAXIMIZE
from autorag.types import QuestionType

_CONSTRAINT_RE = re.compile(r"^\s*(<=|>=|<|>)\s*([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)\s*$")


class SpecError(ValueError):
    """A pipeline.yaml that cannot be loaded or compiled."""


class _Section(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Constraint(_Section):
    metric: str
    op: Literal["<", "<=", ">", ">="]
    value: float

    def violation(self, observed: float) -> float:
        """<= 0 when satisfied, otherwise how far over the line (Optuna's convention)."""
        if self.op in ("<", "<="):
            return observed - self.value
        return self.value - observed

    def satisfied(self, observed: float) -> bool:
        return {
            "<": observed < self.value,
            "<=": observed <= self.value,
            ">": observed > self.value,
            ">=": observed >= self.value,
        }[self.op]

    def __str__(self) -> str:
        return f"{self.metric} {self.op} {self.value:g}"


class ObjectiveSpec(_Section):
    maximize: str = "answer_correctness"
    constraints: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _known(self) -> ObjectiveSpec:
        if self.maximize not in MAXIMIZE:
            raise ValueError(f"objective.maximize must be one of {sorted(MAXIMIZE)}")
        for metric, rule in self.constraints.items():
            if metric not in KNOWN_METRICS:
                raise ValueError(f"unknown constraint metric {metric!r}")
            if not _CONSTRAINT_RE.match(rule):
                raise ValueError(f"constraint for {metric} must look like '< 4000', got {rule!r}")
        return self

    def parsed_constraints(self) -> list[Constraint]:
        parsed = []
        for metric, rule in sorted(self.constraints.items()):
            match = _CONSTRAINT_RE.match(rule)
            assert match is not None
            parsed.append(Constraint(metric=metric, op=match.group(1), value=float(match.group(2))))
        return parsed


class SplitSpec(_Section):
    opt: float = Field(default=0.5, gt=0)
    cv: float = Field(default=0.3, gt=0)
    holdout: float = Field(default=0.2, gt=0)

    @model_validator(mode="after")
    def _sum_to_one(self) -> SplitSpec:
        if abs(self.opt + self.cv + self.holdout - 1.0) > 1e-6:
            raise ValueError("splits must sum to 1")
        return self


class EvalSetSpec(_Section):
    n: int = Field(default=200, ge=10)
    # Share of synthetic questions; the rest come from the human seed file.
    synthetic_fraction: float = Field(default=0.6, ge=0.0, le=1.0)
    human: str | None = None
    mix: dict[QuestionType, float] = Field(
        default_factory=lambda: {"factoid": 0.4, "paraphrase": 0.35, "multi_hop": 0.25}
    )
    # Human questions count more: synthetic ones can be unrepresentative.
    weights: dict[Literal["human", "synthetic"], float] = Field(
        default_factory=lambda: {"human": 2.0, "synthetic": 1.0}
    )
    splits: SplitSpec = Field(default_factory=SplitSpec)
    folds: int = Field(default=5, ge=2, le=20)
    # "template" (offline) or a Claude model id.
    generator: str = "template"
    seed: int = 0


class FidelitySpec(_Section):
    min_questions: int = Field(default=50, ge=1)
    eta: int = Field(default=3, ge=2)


class OptimizerSpec(_Section):
    sampler: Literal["tpe", "random", "grid"] = "tpe"
    trials: int = Field(default=150, ge=1)
    seed: int = 0
    fidelity: FidelitySpec = Field(default_factory=FidelitySpec)
    # Re-draw the low-fidelity question subset every N trials so no small
    # subset gets over-fitted (eval-set rotation).
    rotate_every: int = Field(default=25, ge=0)
    grid_points: int = Field(default=3, ge=2)
    n_jobs: int = Field(default=1, ge=1)
    study_name: str | None = None


class GuardSpec(_Section):
    # Maximum tolerated optimisation-vs-holdout gap (2 points on a 0-1 scale).
    max_gap: float = Field(default=0.02, ge=0.0)
    # How many of the best trials are re-scored on the CV folds.
    top_n: int = Field(default=5, ge=1)
    # Subtracted from the objective per unit of config complexity.
    complexity_penalty: float = Field(default=0.0, ge=0.0)


class FinetuneSpec(_Section):
    # Mine hard negatives and fine-tune every N completed trials (0 = only on demand).
    every_n_trials: int = Field(default=0, ge=0)
    embedder: bool = True
    reranker: bool = True
    # Reranker used for `ft:reranker@latest` until a fine-tuned one exists.
    reranker_base: str = "lexical"
    negatives_per_question: int = Field(default=4, ge=1)
    epochs: int = Field(default=20, ge=1)
    learning_rate: float = Field(default=0.05, gt=0)


class BudgetSpec(_Section):
    usd: float | None = Field(default=None, gt=0)
    gpu_hours: float | None = Field(default=None, gt=0)


class Price(_Section):
    input_per_mtok: float = Field(ge=0)
    output_per_mtok: float = Field(ge=0)


StageValues = dict[str, ParamSpec | Scalar]


class PipelineSpec(_Section):
    stages: dict[str, StageValues] = Field(default_factory=dict)
    objective: ObjectiveSpec = Field(default_factory=ObjectiveSpec)
    corpus: str | None = None
    workdir: str = ".autorag"
    evalset: EvalSetSpec = Field(default_factory=EvalSetSpec)
    optimizer: OptimizerSpec = Field(default_factory=OptimizerSpec)
    guard: GuardSpec = Field(default_factory=GuardSpec)
    finetune: FinetuneSpec = Field(default_factory=FinetuneSpec)
    budget: BudgetSpec = Field(default_factory=BudgetSpec)
    judges: list[str] = Field(default_factory=lambda: ["lexical", "semantic"])
    # answer_correctness = judge_weight * judge + (1 - judge_weight) * max(EM, F1)
    judge_weight: float = Field(default=0.7, ge=0.0, le=1.0)
    # USD per million tokens, for models without a built-in price.
    pricing: dict[str, Price] = Field(default_factory=dict)
    # A hand-tuned reference config, evaluated first and reported against.
    baseline: dict[str, dict[str, Scalar]] | None = None

    _base_dir: Path = PrivateAttr(default_factory=Path.cwd)

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    def resolve(self, path: str | Path) -> Path:
        candidate = Path(path)
        return candidate if candidate.is_absolute() else (self._base_dir / candidate).resolve()

    @property
    def workdir_path(self) -> Path:
        return self.resolve(self.workdir)

    @property
    def corpus_path(self) -> Path:
        if not self.corpus:
            raise SpecError("pipeline.yaml has no `corpus:` path")
        return self.resolve(self.corpus)


def _apply_env(raw: dict[str, Any]) -> dict[str, Any]:
    """Environment variables override the file (secrets and caps never live in YAML)."""
    if budget := os.environ.get("AUTORAG_BUDGET_USD"):
        raw.setdefault("budget", {})
        raw["budget"] = {**raw["budget"], "usd": float(budget)}
    if judges := os.environ.get("JUDGE_MODELS"):
        raw["judges"] = [j.strip() for j in judges.split(",") if j.strip()]
    return raw


def _format_error(exc: ValidationError) -> str:
    lines = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"])
        lines.append(f"  {location}: {error['msg']}")
    return "\n".join(lines)


def parse_spec(raw: dict[str, Any], base_dir: Path | None = None) -> PipelineSpec:
    try:
        spec = PipelineSpec.model_validate(_apply_env(dict(raw)))
    except ValidationError as exc:
        raise SpecError(f"invalid pipeline spec:\n{_format_error(exc)}") from exc
    spec._base_dir = (base_dir or Path.cwd()).resolve()
    return spec


def load_spec(path: Path | str) -> PipelineSpec:
    file = Path(path)
    if not file.exists():
        raise SpecError(f"pipeline spec not found: {file}")
    try:
        raw = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise SpecError(f"{file} is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise SpecError(f"{file} must contain a mapping at the top level")
    return parse_spec(raw, base_dir=file.parent)
