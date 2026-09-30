"""A stage is a pure function of (inputs, params), executed through the cache."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict

from autorag.cache.cas import CacheResult, ContentStore, cache_key

InT = TypeVar("InT")
OutT = TypeVar("OutT")
ParamsT = TypeVar("ParamsT")


class StageParams(BaseModel):
    """Base for stage parameter models: immutable, and unknown keys are errors."""

    model_config = ConfigDict(frozen=True, extra="forbid")


@dataclass(frozen=True)
class Stage(Generic[InT, ParamsT, OutT]):
    name: str
    # Bump when the stage's logic changes, or stale cache entries are reused.
    code_version: str
    fn: Callable[[InT, ParamsT], OutT]

    def key(self, params: Any, upstream_key: str) -> str:
        return cache_key(self.name, params, upstream_key, self.code_version)

    def run(
        self,
        store: ContentStore,
        params: ParamsT,
        upstream_key: str,
        inputs: Callable[[], InT],
        key_params: Any | None = None,
    ) -> CacheResult[OutT]:
        """Resolve this stage's output from the cache by hash(inputs, params).

        `inputs` is a thunk so a cache hit never materialises upstream artifacts.
        `key_params` narrows what the key depends on when only part of `params`
        affects the output (e.g. retrieval depth but not the final top-k slice).
        """
        return store.get_or_compute(
            self.name,
            params if key_params is None else key_params,
            upstream_key,
            self.code_version,
            lambda: self.fn(inputs(), params),
        )
