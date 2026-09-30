"""Content-addressed store for stage artifacts (FR-04).

    key = sha256(stage_name, params, upstream_key, code_version)

Small artifacts (per-question retrieval results, LLM outputs) live inline in a
SQLite table; large ones (embeddings, indexes) spill to files under objects/.
Every artifact carries the sha256 of its serialised bytes, verified on read, so
a trial is reproducible from the same keys.

Artifacts are pickled, so the cache directory must be trusted local state.
"""

from __future__ import annotations

import os
import pickle
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generic, TypeVar

from autorag.hashing import sha256_hex, stable_hash
from autorag.log import get_logger

log = get_logger(__name__)

T = TypeVar("T")

INLINE_LIMIT_BYTES = 1 << 20  # larger artifacts spill to objects/
_PICKLE_PROTOCOL = 5

_SCHEMA = """
CREATE TABLE IF NOT EXISTS artifacts (
    key TEXT PRIMARY KEY,
    stage TEXT NOT NULL,
    code_version TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    compute_seconds REAL NOT NULL,
    created_at REAL NOT NULL,
    inline BLOB
);
CREATE INDEX IF NOT EXISTS artifacts_stage ON artifacts(stage);
"""


def cache_key(stage_name: str, params: Any, upstream_key: str, code_version: str) -> str:
    return stable_hash(
        {
            "stage": stage_name,
            "params": params,
            "upstream": upstream_key,
            "code_version": code_version,
        }
    )


@dataclass(frozen=True)
class CacheResult(Generic[T]):
    value: T
    key: str
    hit: bool


@dataclass
class StageStats:
    hits: int = 0
    misses: int = 0
    saved_seconds: float = 0.0
    compute_seconds: float = 0.0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


@dataclass
class CacheStats:
    stages: dict[str, StageStats] = field(default_factory=dict)

    @property
    def hits(self) -> int:
        return sum(s.hits for s in self.stages.values())

    @property
    def misses(self) -> int:
        return sum(s.misses for s in self.stages.values())

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    @property
    def saved_seconds(self) -> float:
        return sum(s.saved_seconds for s in self.stages.values())

    def as_dict(self) -> dict[str, Any]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hit_rate, 4),
            "saved_seconds": round(self.saved_seconds, 3),
            "stages": {
                name: {
                    "hits": s.hits,
                    "misses": s.misses,
                    "hit_rate": round(s.hit_rate, 4),
                    "saved_seconds": round(s.saved_seconds, 3),
                    "compute_seconds": round(s.compute_seconds, 3),
                }
                for name, s in sorted(self.stages.items())
            },
        }


class _MemoryLRU:
    """Byte-bounded LRU of deserialised artifacts, so hot stages skip unpickling."""

    def __init__(self, max_bytes: int) -> None:
        self._max_bytes = max_bytes
        self._items: OrderedDict[str, tuple[Any, int, float]] = OrderedDict()
        self._bytes = 0

    def get(self, key: str) -> tuple[Any, float] | None:
        if key not in self._items:
            return None
        self._items.move_to_end(key)
        value, _, seconds = self._items[key]
        return value, seconds

    def put(self, key: str, value: Any, size: int, seconds: float) -> None:
        if size > self._max_bytes:
            return
        if key in self._items:
            self._bytes -= self._items.pop(key)[1]
        self._items[key] = (value, size, seconds)
        self._bytes += size
        while self._bytes > self._max_bytes:
            _, (_, evicted, _) = self._items.popitem(last=False)
            self._bytes -= evicted

    def clear(self) -> None:
        self._items.clear()
        self._bytes = 0


class ContentStore:
    """The cache API. All stage side effects go through `get_or_compute`."""

    def __init__(self, root: Path | str, memory_bytes: int = 512 << 20) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._objects = self.root / "objects"
        self._db_path = self.root / "index.sqlite"
        self._local = threading.local()
        self._lock = threading.Lock()
        self._memory = _MemoryLRU(memory_bytes)
        self._stats = CacheStats()
        with self._connection() as conn:
            conn.executescript(_SCHEMA)

    # -- connections ---------------------------------------------------------

    def _connection(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self._db_path, timeout=60.0)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            self._local.conn = conn
        return conn

    def close(self) -> None:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    # -- primitives ----------------------------------------------------------

    def _object_path(self, key: str) -> Path:
        return self._objects / key[:2] / f"{key}.bin"

    def _read(self, key: str) -> tuple[bytes, str, float] | None:
        row = (
            self._connection()
            .execute(
                "SELECT content_sha256, compute_seconds, inline FROM artifacts WHERE key = ?",
                (key,),
            )
            .fetchone()
        )
        if row is None:
            return None
        digest, compute_seconds, inline = row
        if inline is not None:
            return bytes(inline), digest, compute_seconds
        path = self._object_path(key)
        if not path.exists():
            log.warning("cache_object_missing", key=key[:12], path=str(path))
            return None
        return path.read_bytes(), digest, compute_seconds

    def contains(self, key: str) -> bool:
        return self._load(key) is not None

    def _load(self, key: str) -> tuple[Any, float] | None:
        """Return (artifact, seconds it took to compute), or None on a miss."""
        with self._lock:
            cached = self._memory.get(key)
        if cached is not None:
            return cached
        record = self._read(key)
        if record is None:
            return None
        blob, digest, seconds = record
        if sha256_hex(blob) != digest:
            # Treated as a miss so the stage recomputes and overwrites it.
            log.error("cache_artifact_corrupt", key=key[:12], expected=digest[:12])
            return None
        value = pickle.loads(blob)  # noqa: S301 - trusted local cache
        with self._lock:
            self._memory.put(key, value, len(blob), seconds)
        return value, seconds

    def get(self, key: str) -> tuple[bool, Any]:
        """Return (found, artifact). Artifacts are shared, so treat them as immutable."""
        loaded = self._load(key)
        return (False, None) if loaded is None else (True, loaded[0])

    def put(
        self, key: str, stage: str, code_version: str, value: Any, compute_seconds: float = 0.0
    ) -> str:
        """Store an artifact and return the sha256 of its serialised bytes."""
        blob = pickle.dumps(value, protocol=_PICKLE_PROTOCOL)
        digest = sha256_hex(blob)
        inline: bytes | None = blob
        if len(blob) > INLINE_LIMIT_BYTES:
            path = self._object_path(key)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_bytes(blob)
            os.replace(tmp, path)  # atomic: readers never see a partial object
            inline = None
        conn = self._connection()
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO artifacts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (key, stage, code_version, digest, len(blob), compute_seconds, time.time(), inline),
            )
        with self._lock:
            self._memory.put(key, value, len(blob), compute_seconds)
        return digest

    def content_hash(self, key: str) -> str | None:
        row = (
            self._connection()
            .execute("SELECT content_sha256 FROM artifacts WHERE key = ?", (key,))
            .fetchone()
        )
        return row[0] if row else None

    # -- the cache API -------------------------------------------------------

    def get_or_compute(
        self,
        stage: str,
        params: Any,
        upstream_key: str,
        code_version: str,
        compute: Callable[[], T],
    ) -> CacheResult[T]:
        key = cache_key(stage, params, upstream_key, code_version)
        loaded = self._load(key)
        if loaded is not None:
            value, seconds = loaded
            self._record(stage, hit=True, seconds=seconds)
            return CacheResult(value=value, key=key, hit=True)
        started = time.perf_counter()
        value = compute()
        elapsed = time.perf_counter() - started
        self.put(key, stage, code_version, value, compute_seconds=elapsed)
        self._record(stage, hit=False, seconds=elapsed)
        return CacheResult(value=value, key=key, hit=False)

    def _record(self, stage: str, hit: bool, seconds: float) -> None:
        with self._lock:
            stats = self._stats.stages.setdefault(stage, StageStats())
            if hit:
                stats.hits += 1
                stats.saved_seconds += seconds
            else:
                stats.misses += 1
                stats.compute_seconds += seconds

    # -- introspection -------------------------------------------------------

    def stats(self) -> CacheStats:
        """Hit/miss counters for this process since the store was opened."""
        with self._lock:
            return CacheStats(
                stages={name: StageStats(**vars(s)) for name, s in self._stats.stages.items()}
            )

    def reset_stats(self) -> None:
        with self._lock:
            self._stats = CacheStats()

    def summary(self) -> dict[str, dict[str, int]]:
        """Artifact counts and bytes per stage, across all runs."""
        rows = (
            self._connection()
            .execute("SELECT stage, COUNT(*), SUM(size_bytes) FROM artifacts GROUP BY stage")
            .fetchall()
        )
        return {stage: {"artifacts": n, "bytes": int(size or 0)} for stage, n, size in rows}

    def clear(self, stage: str | None = None) -> int:
        """Drop all artifacts, or only those of one stage. Returns how many were removed."""
        conn = self._connection()
        where, args = ("WHERE stage = ?", (stage,)) if stage else ("", ())
        keys = [row[0] for row in conn.execute(f"SELECT key FROM artifacts {where}", args)]
        for key in keys:
            self._object_path(key).unlink(missing_ok=True)
        with conn:
            conn.execute(f"DELETE FROM artifacts {where}", args)
        with self._lock:
            self._memory.clear()
        log.info("cache_cleared", stage=stage or "*", artifacts=len(keys))
        return len(keys)
