"""Compile a PipelineSpec into a stage DAG plus a sampleable search space."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from autorag.dsl.schema import PipelineSpec, SpecError
from autorag.dsl.search_spaces import (
    Condition,
    ConditionError,
    ParamSpec,
    Scalar,
    endpoints,
    grid_values,
    space_size,
    suggest,
)
from autorag.hashing import stable_hash
from autorag.stages.base import StageParams
from autorag.stages.chunk import ChunkParams
from autorag.stages.embed import EmbedParams, known_embedder
from autorag.stages.generate import GenerateParams, known_generator
from autorag.stages.index import IndexParams
from autorag.stages.pack import PackParams
from autorag.stages.rerank import RerankParams, known_reranker
from autorag.stages.retrieve import RetrieveParams

STAGE_PARAMS: dict[str, type[StageParams]] = {
    "chunk": ChunkParams,
    "embed": EmbedParams,
    "index": IndexParams,
    "retrieve": RetrieveParams,
    "rerank": RerankParams,
    "pack": PackParams,
    "generate": GenerateParams,
}
STAGE_ORDER = tuple(STAGE_PARAMS)

_MODEL_CHECKS = {
    ("embed", "model"): (known_embedder, "embedding model"),
    ("rerank", "model"): (known_reranker, "re-ranker"),
    ("generate", "model"): (known_generator, "generator"),
}


@dataclass(frozen=True)
class StageNode:
    name: str
    depends_on: tuple[str, ...]


# `bm25` is internal: it hangs off the chunks and feeds retrieval, so a change
# to the embedding model never rebuilds it.
DAG: tuple[StageNode, ...] = (
    StageNode("chunk", ()),
    StageNode("embed", ("chunk",)),
    StageNode("index", ("embed",)),
    StageNode("bm25", ("chunk",)),
    StageNode("retrieve", ("index", "bm25")),
    StageNode("rerank", ("retrieve",)),
    StageNode("pack", ("rerank",)),
    StageNode("generate", ("pack",)),
)


def downstream(stage: str) -> frozenset[str]:
    """Every stage whose output changes when `stage`'s parameters change."""
    affected = {stage}
    changed = True
    while changed:
        changed = False
        for node in DAG:
            if node.name not in affected and affected.intersection(node.depends_on):
                affected.add(node.name)
                changed = True
    return frozenset(affected)


def reused_when_changed(stage: str) -> tuple[str, ...]:
    """Stages served from cache when only `stage`'s parameters change."""
    affected = downstream(stage)
    return tuple(node.name for node in DAG if node.name not in affected)


class PipelineConfig(BaseModel):
    """One concrete point in the search space: fully resolved stage parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk: ChunkParams = Field(default_factory=ChunkParams)
    embed: EmbedParams = Field(default_factory=EmbedParams)
    index: IndexParams = Field(default_factory=IndexParams)
    retrieve: RetrieveParams = Field(default_factory=RetrieveParams)
    rerank: RerankParams = Field(default_factory=RerankParams)
    pack: PackParams = Field(default_factory=PackParams)
    generate: GenerateParams = Field(default_factory=GenerateParams)

    @property
    def key(self) -> str:
        return stable_hash(self)

    def flat(self) -> dict[str, Any]:
        return {
            f"{stage}.{name}": value
            for stage in STAGE_ORDER
            for name, value in getattr(self, stage).model_dump(mode="json").items()
        }

    def describe(self) -> str:
        """One line in the style of the report: what this config actually does."""
        c, r, k = self.chunk, self.retrieve, self.rerank
        parts = [
            f"{c.strategy}-chunk {c.size_tokens}/{c.overlap:.2g}",
            self.embed.model,
            f"hybrid a={r.hybrid_alpha:.2f} ({r.fusion})" if r.mode == "hybrid" else r.mode,
            f"k={r.top_k}",
            f"rerank {k.model} keep {k.keep}" if k.model != "none" else "no rerank",
            f"pack {self.pack.order} {self.pack.budget_tokens}t"
            + (
                f" compress {self.pack.compression_keep:.2g}"
                if self.pack.compression != "none"
                else ""
            ),
            f"{self.generate.model}/{self.generate.prompt}",
        ]
        return " · ".join(parts)


@dataclass(frozen=True)
class SearchParam:
    stage: str
    name: str
    spec: ParamSpec
    condition: Condition | None

    @property
    def qualified(self) -> str:
        return f"{self.stage}.{self.name}"


class CompiledPipeline:
    """The search space plus the fixed values, ready for the optimiser."""

    def __init__(
        self,
        spec: PipelineSpec,
        params: tuple[SearchParam, ...],
        fixed: dict[str, dict[str, Scalar]],
    ) -> None:
        self.spec = spec
        self.params = params
        self.fixed = fixed
        self.dag = DAG
        # Fixed values and defaults are visible to `when:` conditions too.
        self._base_context = {
            f"{stage}.{name}": value
            for stage in STAGE_ORDER
            for name, value in {
                **STAGE_PARAMS[stage]().model_dump(),
                **fixed.get(stage, {}),
            }.items()
        }

    @property
    def is_empty(self) -> bool:
        return not self.params

    def _build(self, values: Mapping[str, Any]) -> PipelineConfig:
        per_stage: dict[str, dict[str, Any]] = {
            stage: dict(self.fixed.get(stage, {})) for stage in STAGE_ORDER
        }
        for qualified, value in values.items():
            stage, name = qualified.split(".", 1)
            per_stage[stage][name] = value
        try:
            return PipelineConfig(**{s: STAGE_PARAMS[s](**v) for s, v in per_stage.items()})
        except ValidationError as exc:
            raise SpecError(f"sampled an invalid config {dict(values)}: {exc}") from exc

    def _active(self, param: SearchParam, values: Mapping[str, Any]) -> bool:
        return param.condition is None or param.condition(values)

    def _context(self, values: Mapping[str, Any]) -> dict[str, Any]:
        return {**self._base_context, **values}

    def sample(self, trial: Any) -> PipelineConfig:
        """Define-by-run sampling: inactive conditional parameters are never suggested."""
        values: dict[str, Any] = {}
        for param in self.params:
            if self._active(param, self._context(values)):
                values[param.qualified] = suggest(trial, param.qualified, param.spec)
        return self._build(values)

    def config_from(self, values: Mapping[str, Any]) -> PipelineConfig:
        """Build a config from qualified values (e.g. Optuna `trial.params`)."""
        unknown = (
            set(values)
            - {p.qualified for p in self.params}
            - {f"{s}.{n}" for s in STAGE_ORDER for n in STAGE_PARAMS[s].model_fields}
        )
        if unknown:
            raise SpecError(f"unknown parameters: {sorted(unknown)}")
        return self._build(values)

    def config_from_nested(self, nested: Mapping[str, Mapping[str, Any]]) -> PipelineConfig:
        """Build a config from `{stage: {param: value}}`, e.g. the `baseline:` section."""
        unknown_stages = set(nested) - set(STAGE_ORDER)
        if unknown_stages:
            raise SpecError(f"unknown stages: {sorted(unknown_stages)}")
        return self.config_from({f"{s}.{n}": v for s, ps in nested.items() for n, v in ps.items()})

    def trial_params(self, config: PipelineConfig) -> dict[str, Any]:
        """The searchable values a config corresponds to, for `study.enqueue_trial`."""
        flat = config.flat()
        values: dict[str, Any] = {}
        for param in self.params:
            if self._active(param, self._context(values)):
                values[param.qualified] = flat[param.qualified]
        return values

    def grid(self) -> dict[str, list[Scalar]]:
        points = self.spec.optimizer.grid_points
        return {p.qualified: grid_values(p.spec, points) for p in self.params}

    def size(self) -> float:
        total = 1.0
        for param in self.params:
            total *= space_size(param.spec)
        return total

    def baseline(self) -> PipelineConfig | None:
        return self.config_from_nested(self.spec.baseline) if self.spec.baseline else None


def _check_value(stage: str, name: str, value: Scalar, fixed: Mapping[str, Scalar]) -> None:
    model = STAGE_PARAMS[stage]
    try:
        model(**{**fixed, name: value})
    except ValidationError as exc:
        reason = "; ".join(e["msg"] for e in exc.errors())
        raise SpecError(f"stages.{stage}.{name}: value {value!r} is invalid ({reason})") from exc
    check = _MODEL_CHECKS.get((stage, name))
    if check and not check[0](str(value)):
        raise SpecError(f"stages.{stage}.{name}: unknown {check[1]} {value!r}")


def compile_pipeline(spec: PipelineSpec) -> CompiledPipeline:
    unknown = set(spec.stages) - set(STAGE_ORDER)
    if unknown:
        raise SpecError(f"unknown stages {sorted(unknown)}; known stages are {list(STAGE_ORDER)}")

    fixed: dict[str, dict[str, Scalar]] = {}
    declared: list[tuple[str, str, ParamSpec]] = []
    for stage in STAGE_ORDER:
        fields = STAGE_PARAMS[stage].model_fields
        for name, value in spec.stages.get(stage, {}).items():
            if name not in fields:
                raise SpecError(
                    f"stages.{stage}.{name} is not a parameter; {stage} accepts {sorted(fields)}"
                )
            if isinstance(value, BaseModel):
                declared.append((stage, name, value))  # type: ignore[arg-type]
            else:
                fixed.setdefault(stage, {})[name] = value

    for stage, values in fixed.items():
        for name, value in values.items():
            _check_value(stage, name, value, {k: v for k, v in values.items() if k != name})

    params: list[SearchParam] = []
    seen: set[str] = set()
    searchable = {f"{stage}.{name}" for stage, name, _ in declared}
    for stage, name, param_spec in declared:
        for value in endpoints(param_spec):
            _check_value(stage, name, value, fixed.get(stage, {}))
        condition = None
        if param_spec.when:
            try:
                condition = Condition(param_spec.when, stage)
            except ConditionError as exc:
                raise SpecError(f"stages.{stage}.{name}.when: {exc}") from exc
            later = (condition.references & searchable) - seen
            if later:
                raise SpecError(
                    f"stages.{stage}.{name}.when refers to {sorted(later)}, which are sampled "
                    "later; conditions may only use earlier parameters"
                )
            known = {f"{s}.{n}" for s in STAGE_ORDER for n in STAGE_PARAMS[s].model_fields}
            missing = condition.references - known
            if missing:
                raise SpecError(f"stages.{stage}.{name}.when refers to unknown {sorted(missing)}")
        params.append(SearchParam(stage, name, param_spec, condition))
        seen.add(f"{stage}.{name}")
    return CompiledPipeline(spec, tuple(params), fixed)
