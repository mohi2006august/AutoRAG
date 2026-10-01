"""Versioned registry of fine-tuned embedders and re-rankers.

Search spaces refer to fine-tuned models as `ft:<family>@latest` (or a pinned
`@v0003`). A trial resolves `latest` to a concrete, immutable version before
hashing its params, so cache keys never point at a moving target.

    <root>/<kind>/<family>/v0001/manifest.json   # written last: marks the version complete
    <root>/<kind>/<family>/v0001/...             # backend-specific weights
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from autorag.log import get_logger

log = get_logger(__name__)

ModelKind = Literal["embedder", "reranker"]

FT_PREFIX = "ft:"
# `ft:reranker@latest` means "the newest fine-tuned re-ranker, whatever its base".
ANY_RERANKER_FAMILY = "reranker"
_FT_RE = re.compile(r"^ft:(?P<family>[^@]+)(?:@(?P<tag>latest|v\d+))?$")
_MANIFEST = "manifest.json"


class RegistryError(LookupError):
    pass


class ModelVersion(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: ModelKind
    family: str
    version: int = Field(ge=1)
    backend: str
    base: str
    fingerprint: str
    created_at: str
    metrics: dict[str, float] = Field(default_factory=dict)
    training: dict[str, Any] = Field(default_factory=dict)

    @property
    def tag(self) -> str:
        return f"v{self.version:04d}"

    @property
    def name(self) -> str:
        return f"{FT_PREFIX}{self.family}@{self.tag}"


def is_finetuned(name: str) -> bool:
    return name.startswith(FT_PREFIX)


def parse_finetuned(name: str) -> tuple[str, str]:
    """`ft:bge-base@latest` -> ("bge-base", "latest")."""
    match = _FT_RE.match(name)
    if not match:
        raise RegistryError(f"not a fine-tuned model reference: {name!r}")
    return match.group("family"), match.group("tag") or "latest"


class ModelRegistry:
    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    def _family_dir(self, kind: ModelKind, family: str) -> Path:
        return self.root / kind / family.replace("/", "__")

    def path(self, version: ModelVersion) -> Path:
        return self._family_dir(version.kind, version.family) / version.tag

    def versions(self, kind: ModelKind, family: str | None = None) -> list[ModelVersion]:
        """Completed versions, oldest first. `family=None` spans every family."""
        kind_dir = self.root / kind
        if not kind_dir.exists():
            return []
        pattern = f"{family.replace('/', '__')}/v*/{_MANIFEST}" if family else f"*/v*/{_MANIFEST}"
        found = [
            ModelVersion.model_validate_json(manifest.read_text(encoding="utf-8"))
            for manifest in kind_dir.glob(pattern)
        ]
        return sorted(found, key=lambda v: (v.created_at, v.family, v.version))

    def latest(self, kind: ModelKind, family: str) -> ModelVersion | None:
        if kind == "reranker" and family == ANY_RERANKER_FAMILY:
            versions = self.versions(kind)
        else:
            versions = sorted(self.versions(kind, family), key=lambda v: v.version)
        return versions[-1] if versions else None

    def allocate(self, kind: ModelKind, family: str) -> tuple[int, Path]:
        """Reserve the next version directory. It only becomes visible on `commit`."""
        family_dir = self._family_dir(kind, family)
        family_dir.mkdir(parents=True, exist_ok=True)
        taken = [int(p.name[1:]) for p in family_dir.glob("v*") if p.name[1:].isdigit()]
        version = max(taken, default=0) + 1
        path = family_dir / f"v{version:04d}"
        path.mkdir()
        return version, path

    def commit(
        self,
        kind: ModelKind,
        family: str,
        version: int,
        backend: str,
        base: str,
        fingerprint: str,
        metrics: dict[str, float] | None = None,
        training: dict[str, Any] | None = None,
    ) -> ModelVersion:
        record = ModelVersion(
            kind=kind,
            family=family,
            version=version,
            backend=backend,
            base=base,
            fingerprint=fingerprint,
            created_at=datetime.now(UTC).isoformat(timespec="microseconds"),
            metrics=metrics or {},
            training=training or {},
        )
        manifest = self.path(record) / _MANIFEST
        manifest.write_text(
            json.dumps(record.model_dump(mode="json"), indent=2, sort_keys=True), encoding="utf-8"
        )
        log.info("model_registered", name=record.name, backend=backend, base=base)
        return record

    def get(self, kind: ModelKind, name: str) -> ModelVersion:
        """Load a pinned reference such as `ft:bge-base@v0002`."""
        family, tag = parse_finetuned(name)
        if tag == "latest":
            found = self.latest(kind, family)
        else:
            wanted = int(tag[1:])
            pool = self.versions(kind, None if family == ANY_RERANKER_FAMILY else family)
            found = next((v for v in pool if v.version == wanted), None)
        if found is None:
            raise RegistryError(f"no fine-tuned {kind} matches {name!r} under {self.root}")
        return found

    def resolve(self, kind: ModelKind, name: str, fallback: str | None = None) -> str:
        """Turn any model name into a concrete one.

        `ft:x@latest` becomes the pinned newest version. Before the first
        fine-tune exists it falls back to the base model so early trials still
        run; the fallback is logged and recorded in the trial's resolved config.
        """
        if not is_finetuned(name):
            return name
        family, tag = parse_finetuned(name)
        if tag != "latest":
            return self.get(kind, name).name
        found = self.latest(kind, family)
        if found is not None:
            return found.name
        base = fallback if fallback is not None else family
        log.debug("finetuned_model_unavailable", requested=name, using=base)
        return base
