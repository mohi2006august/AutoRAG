"""Per-question eval results in DuckDB, for analysis and the failure explorer.

Holdout results are never written here: the vault only releases aggregates.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import duckdb

from autorag.optimize.orchestrator import QuestionResult

_SCHEMA = """
CREATE TABLE IF NOT EXISTS question_results (
    study VARCHAR NOT NULL,
    trial INTEGER NOT NULL,
    split VARCHAR NOT NULL,
    fidelity INTEGER NOT NULL,
    qid VARCHAR NOT NULL,
    answer VARCHAR,
    answer_correctness DOUBLE,
    recall_at_k DOUBLE,
    context_recall DOUBLE,
    ndcg_at_10 DOUBLE,
    latency_ms DOUBLE,
    cost_usd DOUBLE,
    retrieved VARCHAR,
    context VARCHAR,
    metrics VARCHAR,
    recorded_at TIMESTAMP DEFAULT current_timestamp
)
"""

_ALLOWED_SPLITS = frozenset({"opt", "cv"})

_METRIC_COLUMNS = (
    "answer_correctness",
    "recall_at_k",
    "context_recall",
    "ndcg_at_10",
    "latency_ms",
    "cost_usd",
)
_COLUMN_TYPES = {
    "study": "VARCHAR",
    "trial": "INTEGER",
    "split": "VARCHAR",
    "fidelity": "INTEGER",
    "qid": "VARCHAR",
    "answer": "VARCHAR",
    **{name: "DOUBLE" for name in _METRIC_COLUMNS},
    "retrieved": "VARCHAR",
    "context": "VARCHAR",
    "metrics": "VARCHAR",
}
_BULK_INSERT = (
    f"INSERT INTO question_results ({', '.join(_COLUMN_TYPES)}) "
    f"SELECT {', '.join(f'r.{c}' for c in _COLUMN_TYPES)} FROM "
    f"(SELECT UNNEST(from_json(?, '{json.dumps([_COLUMN_TYPES])}')) AS r)"
)


class ResultsStore:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = duckdb.connect(str(self.path))
        self._conn.execute(_SCHEMA)
        self._lock = threading.Lock()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def record(
        self,
        study: str,
        trial: int,
        split: str,
        fidelity: int,
        results: Sequence[QuestionResult],
    ) -> None:
        """Replace the rows for (study, trial, split) with the latest fidelity's results."""
        if split not in _ALLOWED_SPLITS:
            raise ValueError(f"per-question results are not stored for split {split!r}")
        rows = [
            {
                "study": study,
                "trial": trial,
                "split": split,
                "fidelity": fidelity,
                "qid": r.qid,
                "answer": r.answer,
                **{name: float(r.metrics[name]) for name in _METRIC_COLUMNS},
                "retrieved": json.dumps(list(r.retrieved)),
                "context": json.dumps(list(r.context)),
                "metrics": json.dumps({**r.metrics, "judges": r.judges}),
            }
            for r in results
        ]
        with self._lock:
            self._conn.execute("BEGIN TRANSACTION")
            self._conn.execute(
                "DELETE FROM question_results WHERE study = ? AND trial = ? AND split = ?",
                [study, trial, split],
            )
            if rows:
                # One JSON parameter for the whole batch: binding Python values row by
                # row makes DuckDB probe for pandas on every value, which is very slow.
                self._conn.execute(_BULK_INSERT, [json.dumps(rows)])
            self._conn.execute("COMMIT")

    def _rows(self, sql: str, params: list[Any]) -> list[dict[str, Any]]:
        with self._lock:
            cursor = self._conn.execute(sql, params)
            names = [d[0] for d in cursor.description]
            return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]

    def question_results(self, study: str, trial: int, split: str = "opt") -> list[dict[str, Any]]:
        rows = self._rows(
            "SELECT * FROM question_results WHERE study = ? AND trial = ? AND split = ? ORDER BY qid",
            [study, trial, split],
        )
        for row in rows:
            row["retrieved"] = json.loads(row["retrieved"])
            row["context"] = json.loads(row["context"])
            row["metrics"] = json.loads(row["metrics"])
        return rows

    def failures(
        self, study: str, trial: int, threshold: float = 0.5, limit: int = 20
    ) -> list[dict[str, Any]]:
        """Questions the trial still gets wrong, worst first."""
        rows = [
            r for r in self.question_results(study, trial) if r["answer_correctness"] < threshold
        ]
        return sorted(rows, key=lambda r: (r["answer_correctness"], r["qid"]))[:limit]

    def per_question_scores(
        self, study: str, split: str, metric: str = "answer_correctness"
    ) -> dict[int, dict[str, float]]:
        """{trial: {qid: score}} for every trial recorded on a split."""
        if metric not in {"answer_correctness", "recall_at_k", "context_recall", "ndcg_at_10"}:
            raise ValueError(f"unsupported metric {metric!r}")
        out: dict[int, dict[str, float]] = {}
        for row in self._rows(
            f"SELECT trial, qid, {metric} AS score FROM question_results WHERE study = ? AND split = ?",
            [study, split],
        ):
            out.setdefault(row["trial"], {})[row["qid"]] = row["score"]
        return out
