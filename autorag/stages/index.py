"""Vector index with pluggable stores (NFR: pgvector, Qdrant, LanceDB).

The index stage's artifact is a small `IndexHandle`. For the built-in numpy
store the handle is all there is: search runs over the cached embedding
matrix. For an external store, building the handle writes a collection named
after the cache key, so two trials with the same embeddings share it.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from autorag.log import get_logger
from autorag.stages.base import Stage, StageParams

log = get_logger(__name__)

CODE_VERSION = "1"

Backend = Literal["numpy", "lancedb", "qdrant", "pgvector"]
Metric = Literal["cosine", "dot"]


class IndexParams(StageParams):
    backend: Backend = "numpy"
    metric: Metric = "cosine"


class VectorStoreError(RuntimeError):
    pass


@dataclass(frozen=True)
class IndexHandle:
    backend: Backend
    metric: Metric
    name: str
    size: int
    dim: int
    location: str | None = None


class VectorIndex(Protocol):
    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Ids and scores of the k nearest vectors, best first (higher score is closer)."""
        ...


@dataclass(frozen=True)
class IndexInputs:
    vectors: np.ndarray
    # Collection/table name, derived from the upstream cache key.
    name: str
    # Directory for stores that persist to local disk.
    storage_dir: Path


def _missing(extra: str, exc: ImportError) -> VectorStoreError:
    return VectorStoreError(
        f"this vector store needs `uv sync --extra {extra}` ({exc.name} missing)"
    )


def _stale(handle: IndexHandle) -> VectorStoreError:
    return VectorStoreError(
        f"{handle.backend} collection {handle.name!r} is cached but no longer exists; "
        "run `autorag cache clear --stage index` to rebuild it"
    )


# -- numpy ---------------------------------------------------------------------


class NumpyIndex:
    """Exact brute-force search. Vectors are unit length, so cosine equals dot."""

    def __init__(self, vectors: np.ndarray) -> None:
        self._vectors = vectors

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        scores = self._vectors @ query.astype(np.float32)
        k = min(k, scores.shape[0])
        top = np.argpartition(-scores, k - 1)[:k] if k < scores.shape[0] else np.arange(k)
        # Ties break on the lower id so results are reproducible.
        order = top[np.lexsort((top, -scores[top]))]
        return order.astype(np.int64), scores[order].astype(np.float32)


# -- LanceDB -------------------------------------------------------------------


def _lance_connect(location: str) -> Any:
    try:
        import lancedb
    except ImportError as exc:
        raise _missing("lancedb", exc) from exc
    return lancedb.connect(location)


def _lance_build(inputs: IndexInputs, params: IndexParams) -> str:
    location = str(inputs.storage_dir / "lancedb")
    db = _lance_connect(location)
    rows = [{"id": i, "vector": v.tolist()} for i, v in enumerate(inputs.vectors)]
    db.create_table(inputs.name, data=rows, mode="overwrite")
    return location


class LanceIndex:
    def __init__(self, handle: IndexHandle) -> None:
        db = _lance_connect(handle.location or "")
        if handle.name not in db.table_names():
            raise _stale(handle)
        self._table = db.open_table(handle.name)
        self._metric = handle.metric

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        builder = self._table.search(query.astype(np.float32).tolist())
        # `metric` was renamed `distance_type` in newer LanceDB releases.
        set_metric = getattr(builder, "distance_type", None) or builder.metric
        rows = set_metric(self._metric).limit(k).to_list()
        ids = np.array([r["id"] for r in rows], dtype=np.int64)
        distances = np.array([r["_distance"] for r in rows], dtype=np.float32)
        # LanceDB returns distances: cosine distance = 1 - cos, dot distance = -dot.
        scores = 1.0 - distances if self._metric == "cosine" else -distances
        return ids, scores


# -- Qdrant --------------------------------------------------------------------


@lru_cache(maxsize=8)
def _qdrant_client(location: str) -> Any:
    # One client per location for the whole process: local-path mode takes an
    # exclusive lock, so builders and searchers have to share it.
    try:
        from qdrant_client import QdrantClient
    except ImportError as exc:
        raise _missing("qdrant", exc) from exc
    if location.startswith(("http://", "https://")):
        return QdrantClient(url=location, api_key=os.environ.get("QDRANT_API_KEY"))
    return QdrantClient(path=location)


def _qdrant_build(inputs: IndexInputs, params: IndexParams) -> str:
    from qdrant_client import models

    location = os.environ.get("QDRANT_URL") or str(inputs.storage_dir / "qdrant")
    client = _qdrant_client(location)
    if client.collection_exists(inputs.name):
        client.delete_collection(inputs.name)
    distance = models.Distance.COSINE if params.metric == "cosine" else models.Distance.DOT
    client.create_collection(
        inputs.name,
        vectors_config=models.VectorParams(size=inputs.vectors.shape[1], distance=distance),
    )
    client.upload_collection(
        inputs.name,
        vectors=np.asarray(inputs.vectors, dtype=np.float32),
        ids=list(range(inputs.vectors.shape[0])),
        wait=True,
    )
    return location


class QdrantIndex:
    def __init__(self, handle: IndexHandle) -> None:
        self._client = _qdrant_client(handle.location or "")
        if not self._client.collection_exists(handle.name):
            raise _stale(handle)
        self._name = handle.name

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        points = self._client.query_points(
            self._name, query=query.astype(np.float32).tolist(), limit=k
        ).points
        ids = np.array([p.id for p in points], dtype=np.int64)
        return ids, np.array([p.score for p in points], dtype=np.float32)


# -- pgvector ------------------------------------------------------------------

_PG_OPERATOR = {"cosine": "<=>", "dot": "<#>"}
_PG_OPCLASS = {"cosine": "vector_cosine_ops", "dot": "vector_ip_ops"}


def _pg_connect() -> Any:
    try:
        import psycopg
        from pgvector.psycopg import register_vector
    except ImportError as exc:
        raise _missing("pgvector", exc) from exc
    dsn = os.environ.get("PGVECTOR_DSN")
    if not dsn:
        raise VectorStoreError("the pgvector store needs PGVECTOR_DSN in the environment")
    conn = psycopg.connect(dsn, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def _pg_build(inputs: IndexInputs, params: IndexParams) -> str:
    from psycopg import sql

    table = sql.Identifier(inputs.name)
    dim = int(inputs.vectors.shape[1])
    with _pg_connect() as conn:
        conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(table))
        conn.execute(
            sql.SQL("CREATE TABLE {} (id integer PRIMARY KEY, embedding vector({}))").format(
                table, sql.Literal(dim)
            )
        )
        copy_sql = sql.SQL("COPY {} (id, embedding) FROM STDIN WITH (FORMAT BINARY)").format(table)
        with conn.cursor().copy(copy_sql) as copy:
            copy.set_types(["int4", "vector"])
            for i, vector in enumerate(inputs.vectors):
                copy.write_row((i, vector))
        conn.execute(
            sql.SQL("CREATE INDEX ON {} USING hnsw (embedding {})").format(
                table, sql.SQL(_PG_OPCLASS[params.metric])
            )
        )
    return "PGVECTOR_DSN"


class PgVectorIndex:
    def __init__(self, handle: IndexHandle) -> None:
        from psycopg import sql

        self._conn = _pg_connect()
        self._query = sql.SQL(
            "SELECT id, embedding {op} %s AS distance FROM {table} ORDER BY distance LIMIT %s"
        ).format(op=sql.SQL(_PG_OPERATOR[handle.metric]), table=sql.Identifier(handle.name))
        self._metric = handle.metric

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        rows = self._conn.execute(self._query, (query.astype(np.float32), k)).fetchall()
        ids = np.array([r[0] for r in rows], dtype=np.int64)
        distances = np.array([r[1] for r in rows], dtype=np.float32)
        # <=> is cosine distance; <#> is the negative inner product.
        scores = 1.0 - distances if self._metric == "cosine" else -distances
        return ids, scores

    def close(self) -> None:
        self._conn.close()


# -- stage ---------------------------------------------------------------------

_BUILDERS: dict[str, Callable[[IndexInputs, IndexParams], str]] = {
    "lancedb": _lance_build,
    "qdrant": _qdrant_build,
    "pgvector": _pg_build,
}


def build_index(inputs: IndexInputs, params: IndexParams) -> IndexHandle:
    size, dim = inputs.vectors.shape
    location = None
    if params.backend != "numpy":
        location = _BUILDERS[params.backend](inputs, params)
        log.info("index_built", backend=params.backend, name=inputs.name, vectors=size)
    return IndexHandle(
        backend=params.backend,
        metric=params.metric,
        name=inputs.name,
        size=size,
        dim=dim,
        location=location,
    )


def open_index(handle: IndexHandle, vectors: np.ndarray) -> VectorIndex:
    """Open a searcher for a built index. `vectors` backs the numpy store."""
    if handle.backend == "numpy":
        return NumpyIndex(vectors)
    if handle.backend == "lancedb":
        return LanceIndex(handle)
    if handle.backend == "qdrant":
        return QdrantIndex(handle)
    return PgVectorIndex(handle)


STAGE: Stage[IndexInputs, IndexParams, IndexHandle] = Stage(
    name="index", code_version=CODE_VERSION, fn=build_index
)
