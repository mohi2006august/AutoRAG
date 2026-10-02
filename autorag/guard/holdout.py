"""The locked holdout (FR-06). This is the only module that reads holdout questions.

* The holdout is sealed at build time: written compressed with its sha256 in a
  manifest, so tampering or accidental edits are detected before use.
* `evaluate` is the only way to score against it. It runs once per release,
  returns aggregate metrics only, and appends a hash-chained record to an
  append-only audit log. Repeated peeking is how holdouts silently turn into
  training data.

The chain head and entry count are mirrored into the manifest, so editing,
reordering or truncating the log is detected. This is tamper-evident against
accidents and casual edits, not cryptographically tamper-proof: someone who
rewrites both files consistently can still forge history. Ship the log to
external storage if that matters.
"""

from __future__ import annotations

import getpass
import gzip
import json
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from autorag.hashing import canonical_json, sha256_hex
from autorag.log import get_logger
from autorag.types import Question

log = get_logger(__name__)

T = TypeVar("T")

_GENESIS = "0" * 64


class HoldoutAccessError(PermissionError):
    pass


class HoldoutTamperedError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class HoldoutVault:
    SEALED = "holdout.sealed"
    MANIFEST = "holdout.manifest.json"
    AUDIT_LOG = "holdout_access.jsonl"

    def __init__(self, directory: Path | str) -> None:
        self.directory = Path(directory)

    @property
    def _sealed(self) -> Path:
        return self.directory / self.SEALED

    @property
    def _manifest(self) -> Path:
        return self.directory / self.MANIFEST

    @property
    def _log(self) -> Path:
        return self.directory / self.AUDIT_LOG

    @property
    def is_sealed(self) -> bool:
        return self._sealed.exists() and self._manifest.exists()

    def manifest(self) -> dict[str, Any]:
        if not self.is_sealed:
            raise HoldoutAccessError(f"no sealed holdout in {self.directory}")
        return json.loads(self._manifest.read_text(encoding="utf-8"))

    @property
    def size(self) -> int:
        return int(self.manifest()["n"])

    # -- sealing -------------------------------------------------------------

    def seal(self, questions: Sequence[Question], corpus_key: str, overwrite: bool = False) -> None:
        if self.is_sealed and not overwrite:
            raise HoldoutAccessError(
                "a holdout is already sealed here; rebuilding the eval set replaces it only "
                "with overwrite=True, and the replacement is recorded in the audit log"
            )
        self.directory.mkdir(parents=True, exist_ok=True)
        payload = "\n".join(
            q.model_dump_json() for q in sorted(questions, key=lambda q: q.qid)
        ).encode("utf-8")
        # mtime=0 keeps the compressed bytes, and so the checksum, reproducible.
        blob = gzip.compress(payload, mtime=0)
        replaced = self.is_sealed
        self._sealed.write_bytes(blob)
        self._manifest.write_text(
            json.dumps(
                {
                    "n": len(questions),
                    "sha256": sha256_hex(blob),
                    "corpus_key": corpus_key,
                    "sealed_at": _now(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        self._append(
            {
                "event": "resealed" if replaced else "sealed",
                "n": len(questions),
                "actor": getpass.getuser(),
            }
        )
        log.info("holdout_sealed", n=len(questions), replaced=replaced)

    # -- audit log -----------------------------------------------------------

    def access_log(self) -> list[dict[str, Any]]:
        if not self._log.exists():
            return []
        return [
            json.loads(line) for line in self._log.read_text(encoding="utf-8").splitlines() if line
        ]

    def _append(self, record: dict[str, Any]) -> dict[str, Any]:
        entries = self.access_log()
        previous = entries[-1]["hash"] if entries else _GENESIS
        body = {"ts": _now(), **record, "prev_hash": previous}
        body["hash"] = sha256_hex(canonical_json(body))
        with self._log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(body, sort_keys=True) + "\n")
        if self._manifest.exists():
            manifest = json.loads(self._manifest.read_text(encoding="utf-8"))
            manifest["audit_head"] = body["hash"]
            manifest["audit_entries"] = len(entries) + 1
            self._manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return body

    def verify_log(self) -> bool:
        """True if no audit record was edited, removed, reordered or truncated."""
        entries = self.access_log()
        previous = _GENESIS
        for entry in entries:
            body = {k: v for k, v in entry.items() if k != "hash"}
            if (
                entry.get("prev_hash") != previous
                or sha256_hex(canonical_json(body)) != entry["hash"]
            ):
                return False
            previous = entry["hash"]
        if self._manifest.exists():
            manifest = json.loads(self._manifest.read_text(encoding="utf-8"))
            if manifest.get("audit_entries", len(entries)) != len(entries):
                return False
            if entries and manifest.get("audit_head", previous) != previous:
                return False
        return True

    def releases_used(self) -> set[str]:
        return {e["release"] for e in self.access_log() if e.get("event") == "evaluated"}

    # -- the only read path --------------------------------------------------

    def _load(self) -> list[Question]:
        manifest = self.manifest()
        blob = self._sealed.read_bytes()
        if sha256_hex(blob) != manifest["sha256"]:
            raise HoldoutTamperedError("holdout file does not match its sealed checksum")
        if not self.verify_log():
            raise HoldoutTamperedError("holdout audit log has been modified")
        lines = gzip.decompress(blob).decode("utf-8").splitlines()
        return [Question.model_validate_json(line) for line in lines if line]

    def evaluate(
        self,
        release: str,
        candidates: Mapping[str, T],
        evaluate_fn: Callable[[Sequence[Question], T], Mapping[str, float]],
        reason: str,
        actor: str | None = None,
        allow_repeat: bool = False,
    ) -> dict[str, dict[str, float]]:
        """Score each pre-declared candidate on the holdout, once per release.

        `evaluate_fn` must return aggregate metrics; per-question results never
        leave this call. Declaring every candidate up front (e.g. the winner
        and its simpler fallback) keeps this to a single audited access.
        """
        if not candidates:
            raise ValueError("declare at least one candidate")
        if release in self.releases_used() and not allow_repeat:
            raise HoldoutAccessError(
                f"the holdout was already used for release {release!r}; each release gets one "
                "look. Pass allow_repeat=True only with a reason, and it will be audited."
            )
        questions = self._load()
        who = actor or getpass.getuser()
        try:
            results = {
                name: {k: float(v) for k, v in evaluate_fn(questions, candidate).items()}
                for name, candidate in candidates.items()
            }
        except Exception as exc:
            self._append(
                {
                    "event": "failed",
                    "release": release,
                    "actor": who,
                    "reason": reason,
                    "candidates": sorted(candidates),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            raise
        self._append(
            {
                "event": "evaluated",
                "release": release,
                "actor": who,
                "reason": reason,
                "repeat": release in self.releases_used(),
                "candidates": sorted(candidates),
                "results": results,
            }
        )
        log.info("holdout_evaluated", release=release, candidates=len(candidates), actor=who)
        return results
