"""Canonical hashing used for cache keys and artifact fingerprints."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import PurePath
from typing import Any

import numpy as np
from pydantic import BaseModel


def _normalise(obj: Any) -> Any:
    """Reduce an object to JSON-native types with a single canonical shape."""
    if isinstance(obj, BaseModel):
        return _normalise(obj.model_dump(mode="json"))
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _normalise(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _normalise(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalise(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_normalise(v) for v in obj)
    if isinstance(obj, PurePath):
        return obj.as_posix()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float):
        # 0.1 and 0.10000000000000002 must not produce two cache entries.
        return float(f"{obj:.12g}")
    if obj is None or isinstance(obj, (str, int, bool)):
        return obj
    raise TypeError(f"cannot hash object of type {type(obj).__name__}")


def canonical_json(obj: Any) -> str:
    return json.dumps(_normalise(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(data: bytes | str) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def stable_hash(obj: Any) -> str:
    """sha256 of the canonical JSON form; stable across processes and platforms."""
    return sha256_hex(canonical_json(obj))


def combine_keys(*keys: str) -> str:
    """Fold several upstream keys into one, order-sensitive."""
    return sha256_hex("|".join(keys))
