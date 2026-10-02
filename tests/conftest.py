"""Shared fixtures: a small workspace over the example corpus."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def write_spec(tmp_path: Path, **overrides) -> Path:
    """A copy of the example spec pointing at the example corpus, shrunk for tests."""
    spec = yaml.safe_load((EXAMPLES / "pipeline.yaml").read_text(encoding="utf-8"))
    shutil.copy(EXAMPLES / "seeds.jsonl", tmp_path / "seeds.jsonl")
    spec["corpus"] = (EXAMPLES / "corpus").as_posix()
    spec["workdir"] = ".autorag"
    spec["evalset"]["n"] = 60
    spec["optimizer"] |= {
        "trials": 6,
        "fidelity": {"min_questions": 6, "eta": 2},
        "rotate_every": 3,
    }
    spec["finetune"]["every_n_trials"] = 0
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(spec.get(key), dict):
            spec[key] = {**spec[key], **value}
        else:
            spec[key] = value
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture
def spec_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for var in ("AUTORAG_CACHE_DIR", "OPTUNA_STORAGE", "AUTORAG_BUDGET_USD", "JUDGE_MODELS"):
        monkeypatch.delenv(var, raising=False)
    return write_spec(tmp_path)
