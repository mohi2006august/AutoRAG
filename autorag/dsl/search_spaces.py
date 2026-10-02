"""Typed search spaces and the restricted `when:` condition language."""

from __future__ import annotations

import ast
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

Scalar = str | bool | int | float


class _Spec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    # Only sample this parameter when the condition holds, e.g. "mode == 'hybrid'".
    when: str | None = None


class ChoiceSpec(_Spec):
    choice: list[Scalar] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique(self) -> ChoiceSpec:
        if len({repr(v) for v in self.choice}) != len(self.choice):
            raise ValueError("choice values must be unique")
        return self


class IntSpec(_Spec):
    int_: tuple[int, int] = Field(alias="int")
    log: bool = False
    step: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _bounds(self) -> IntSpec:
        low, high = self.int_
        if low >= high:
            raise ValueError(f"int range must have low < high, got [{low}, {high}]")
        if self.log and low < 1:
            raise ValueError("log-scaled int ranges need low >= 1")
        if self.log and self.step not in (None, 1):
            raise ValueError("log-scaled ranges cannot have a step")
        return self


class FloatSpec(_Spec):
    float_: tuple[float, float] = Field(alias="float")
    log: bool = False
    step: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _bounds(self) -> FloatSpec:
        low, high = self.float_
        if low >= high:
            raise ValueError(f"float range must have low < high, got [{low}, {high}]")
        if self.log and low <= 0:
            raise ValueError("log-scaled float ranges need low > 0")
        if self.log and self.step is not None:
            raise ValueError("log-scaled ranges cannot have a step")
        return self


ParamSpec = ChoiceSpec | IntSpec | FloatSpec


def endpoints(spec: ParamSpec) -> list[Scalar]:
    """Values worth validating against the stage's parameter model."""
    if isinstance(spec, ChoiceSpec):
        return list(spec.choice)
    if isinstance(spec, IntSpec):
        return list(spec.int_)
    return list(spec.float_)


def suggest(trial: Any, name: str, spec: ParamSpec) -> Scalar:
    """Sample one value from an Optuna trial."""
    if isinstance(spec, ChoiceSpec):
        return trial.suggest_categorical(name, spec.choice)
    if isinstance(spec, IntSpec):
        low, high = spec.int_
        return trial.suggest_int(name, low, high, step=spec.step or 1, log=spec.log)
    low, high = spec.float_
    return trial.suggest_float(name, low, high, step=spec.step, log=spec.log)


def grid_values(spec: ParamSpec, points: int) -> list[Scalar]:
    """A finite grid for grid search: every choice, or `points` values across a range."""
    if isinstance(spec, ChoiceSpec):
        return list(spec.choice)
    if isinstance(spec, IntSpec):
        low, high = spec.int_
        step = spec.step or 1
        full = list(range(low, high + 1, step))
        if len(full) <= points:
            return full
        raw = np.geomspace(low, high, points) if spec.log else np.linspace(low, high, points)
        snapped = [low + step * round((v - low) / step) for v in raw]
        return sorted({min(high, int(v)) for v in snapped})
    low, high = spec.float_
    raw = np.geomspace(low, high, points) if spec.log else np.linspace(low, high, points)
    if spec.step:
        raw = [low + spec.step * round((v - low) / spec.step) for v in raw]
    return sorted({round(float(v), 10) for v in raw})


# -- conditions ----------------------------------------------------------------

_COMPARATORS = {
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


class ConditionError(ValueError):
    pass


class Condition:
    """A tiny, side-effect-free expression language for `when:` clauses.

    Allowed: comparisons, `and` / `or` / `not`, literals, lists, and parameter
    references, either bare (`mode`, same stage) or qualified (`retrieve.mode`).
    It is interpreted from the AST, never passed to eval().
    """

    def __init__(self, source: str, stage: str) -> None:
        self.source = source
        self._stage = stage
        try:
            self._tree = ast.parse(source, mode="eval").body
        except SyntaxError as exc:
            raise ConditionError(f"invalid condition {source!r}: {exc.msg}") from exc
        self.references: frozenset[str] = frozenset(self._collect(self._tree))

    def _qualify(self, node: ast.expr) -> str:
        if isinstance(node, ast.Name):
            return f"{self._stage}.{node.id}"
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and isinstance(node.ctx, ast.Load)
        ):
            return f"{node.value.id}.{node.attr}"
        raise ConditionError(f"unsupported reference in {self.source!r}")

    def _collect(self, node: ast.expr) -> list[str]:
        if isinstance(node, (ast.Name, ast.Attribute)):
            return [self._qualify(node)]
        if isinstance(node, ast.Constant):
            return []
        if isinstance(node, (ast.List, ast.Tuple)):
            return [ref for item in node.elts for ref in self._collect(item)]
        if isinstance(node, ast.BoolOp):
            return [ref for value in node.values for ref in self._collect(value)]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return self._collect(node.operand)
        if isinstance(node, ast.Compare) and all(type(op) in _COMPARATORS for op in node.ops):
            refs = self._collect(node.left)
            for comparator in node.comparators:
                refs.extend(self._collect(comparator))
            return refs
        raise ConditionError(
            f"unsupported syntax {type(node).__name__} in condition {self.source!r}"
        )

    def _eval(self, node: ast.expr, values: Mapping[str, Any]) -> Any:
        if isinstance(node, (ast.Name, ast.Attribute)):
            name = self._qualify(node)
            if name not in values:
                raise ConditionError(f"{self.source!r} refers to {name}, which is not set yet")
            return values[name]
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, (ast.List, ast.Tuple)):
            return [self._eval(item, values) for item in node.elts]
        if isinstance(node, ast.BoolOp):
            results = (self._eval(v, values) for v in node.values)
            return all(results) if isinstance(node.op, ast.And) else any(results)
        if isinstance(node, ast.UnaryOp):
            return not self._eval(node.operand, values)
        assert isinstance(node, ast.Compare)
        left = self._eval(node.left, values)
        for op, comparator in zip(node.ops, node.comparators, strict=True):
            right = self._eval(comparator, values)
            if not _COMPARATORS[type(op)](left, right):
                return False
            left = right
        return True

    def __call__(self, values: Mapping[str, Any]) -> bool:
        return bool(self._eval(self._tree, values))

    def __repr__(self) -> str:
        return f"Condition({self.source!r})"


def space_size(spec: ParamSpec) -> float:
    """Number of distinct values (inf for continuous ranges)."""
    if isinstance(spec, ChoiceSpec):
        return float(len(spec.choice))
    if isinstance(spec, IntSpec):
        low, high = spec.int_
        return float(len(range(low, high + 1, spec.step or 1)))
    if spec.step:
        low, high = spec.float_
        return float(math.floor((high - low) / spec.step) + 1)
    return math.inf
