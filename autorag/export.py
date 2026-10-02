"""Versioned, deployable pipeline exports.

    <workdir>/exports/v3/pipeline.yaml     concrete stage parameters plus provenance
    <workdir>/exports/v3/models/...        copies of any fine-tuned weights it uses

The exported YAML is self-describing: which trial it came from, the opt, CV
and holdout scores, the release check verdict, the corpus it was tuned on, and
the cache keys and code versions of every stage, so a deployment can be
traced back to the exact artifacts that were evaluated.
"""

from __future__ import annotations

import re
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from autorag import __version__
from autorag.dsl.compile import STAGE_ORDER, STAGE_PARAMS, PipelineConfig
from autorag.finetune.registry import ModelRegistry, is_finetuned
from autorag.guard.selection import ReleaseCheck, Selection
from autorag.hashing import stable_hash
from autorag.stages import chunk, embed, generate, index, pack, rerank, retrieve
from autorag.workspace import Workspace

CODE_VERSIONS = {
    "chunk": chunk.CODE_VERSION,
    "embed": embed.CODE_VERSION,
    "index": index.CODE_VERSION,
    "retrieve": retrieve.CODE_VERSION,
    "rerank": rerank.CODE_VERSION,
    "pack": pack.CODE_VERSION,
    "generate": generate.CODE_VERSION,
}
_RELEASE_RE = re.compile(r"^v(\d+)$")


class ExportError(RuntimeError):
    pass


def next_release(exports_dir: Path) -> str:
    taken = [
        int(m.group(1))
        for p in (exports_dir.iterdir() if exports_dir.exists() else [])
        if (m := _RELEASE_RE.match(p.name))
    ]
    return f"v{max(taken, default=0) + 1}"


def _copy_models(config: PipelineConfig, registry: ModelRegistry, target: Path) -> dict[str, Any]:
    models: dict[str, Any] = {}
    for kind, name in (("embedder", config.embed.model), ("reranker", config.rerank.model)):
        if not is_finetuned(name):
            continue
        version = registry.get(kind, name)  # type: ignore[arg-type]
        destination = target / "models" / kind / version.family.replace("/", "__") / version.tag
        shutil.copytree(registry.path(version), destination)
        models[name] = {
            "kind": kind,
            "base": version.base,
            "backend": version.backend,
            "fingerprint": version.fingerprint,
            "path": destination.relative_to(target).as_posix(),
            "metrics": version.metrics,
        }
    return models


def export_release(
    ws: Workspace,
    selection: Selection,
    check: ReleaseCheck,
    baseline: dict[str, Any] | None = None,
    allow_unverified: bool = False,
) -> Path:
    if check.status == "unverified" and not allow_unverified:
        raise ExportError(
            f"release {check.release} failed its holdout check ({check.message}); "
            "re-run with --allow-unverified to export it anyway"
        )
    target = ws.exports_dir / check.release
    if target.exists():
        raise ExportError(f"{target} already exists; releases are immutable")
    candidate = selection.candidate(check.chosen_trial)
    config = ws.compiled.config_from(candidate.config)
    artifacts = ws.orchestrator.artifact_keys(config)
    target.mkdir(parents=True)
    try:
        models = _copy_models(config, ws.registry, target)
        result = check.results[check.chosen]
        document = {
            "release": check.release,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "autorag_version": __version__,
            "config_hash": stable_hash(config),
            "summary": config.describe(),
            "stages": {s: getattr(config, s).model_dump(mode="json") for s in STAGE_ORDER},
            "models": models,
            "provenance": {
                "study": ws.study_name,
                "trial": check.chosen_trial,
                "corpus_key": ws.corpus.key,
                "code_versions": CODE_VERSIONS,
                "artifacts": artifacts,
            },
            "evaluation": {
                "metric": check.metric,
                "status": check.status,
                "message": check.message,
                "opt": round(result["opt"], 4),
                "cv_mean": round(result["cv_mean"], 4),
                "cv_se": round(result["cv_se"], 4),
                "holdout": round(result["holdout"], 4),
                "holdout_n": result["n"],
                "gap": round(result["gap"], 4),
                "adjusted_gap": round(result["adjusted_gap"], 4),
                "baseline_opt": round(baseline["metrics"][check.metric], 4) if baseline else None,
                "nested_cv": {
                    k: v for k, v in selection.nested.items() if k in ("mean", "se", "optimism")
                },
                "holdout_metrics": {k: round(v, 4) for k, v in result["metrics"].items()},
            },
        }
        (target / "pipeline.yaml").write_text(
            yaml.safe_dump(document, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
    except Exception:
        shutil.rmtree(target, ignore_errors=True)
        raise
    return target


def load_release(path: Path) -> tuple[PipelineConfig, dict[str, Any]]:
    """Read an exported pipeline.yaml back into a config plus its metadata."""
    file = path / "pipeline.yaml" if path.is_dir() else path
    document = yaml.safe_load(file.read_text(encoding="utf-8"))
    stages = {s: STAGE_PARAMS[s](**document["stages"][s]) for s in STAGE_ORDER}
    config = PipelineConfig(**stages)
    if stable_hash(config) != document["config_hash"]:
        raise ExportError(f"{file} was edited after export: its config hash no longer matches")
    return config, document
