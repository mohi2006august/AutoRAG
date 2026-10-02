"""Eval set builder (FR-02): synthetic + human questions, stratified and split.

    autorag evalset build --n 500 --human seeds.jsonl

1. Load the human seed set (quotes are resolved to exact character spans).
2. Generate synthetic questions in the configured factoid / paraphrase /
   multi-hop mix, filling any shortfall from the types that have spare.
3. Label difficulty with a BM25 probe: how hard is the evidence to find for
   a plain keyword retriever?
4. Split into opt / CV folds / locked holdout and seal the holdout.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from autorag.corpus import Corpus
from autorag.dsl.schema import EvalSetSpec
from autorag.evals.generators import GeneratedQuestion, QuestionGenerator
from autorag.evals.relevance import ChunkLocator
from autorag.guard.holdout import HoldoutVault
from autorag.guard.splits import Splits, leaked_groups, make_splits
from autorag.hashing import sha256_hex
from autorag.log import get_logger
from autorag.stages.chunk import ChunkParams, chunk_documents
from autorag.stages.retrieve import BM25Params, build_bm25
from autorag.types import Difficulty, Question, QuestionType, Span

log = get_logger(__name__)

EVALSET_DIR = "evalset"
PROBE_DEPTH = 50


class BuilderError(ValueError):
    pass


# -- human seeds -----------------------------------------------------------------


class _SeedEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doc_id: str
    quote: str = Field(min_length=1)


class _SeedRow(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str | None = None
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    qtype: QuestionType = "factoid"
    evidence: list[_SeedEvidence] = Field(min_length=1)


def _find_quote(text: str, quote: str) -> tuple[int, int] | None:
    start = text.find(quote)
    if start >= 0:
        return start, start + len(quote)
    # Tolerate re-wrapped whitespace in the seed file.
    pattern = re.compile(r"\s+".join(re.escape(word) for word in quote.split()))
    match = pattern.search(text)
    return match.span() if match else None


def load_human_seeds(path: Path, corpus: Corpus, weight: float) -> list[Question]:
    questions: list[Question] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = _SeedRow.model_validate_json(line)
        except ValidationError as exc:
            raise BuilderError(f"{path.name}:{line_no}: {exc.errors()[0]['msg']}") from exc
        spans = []
        for evidence in row.evidence:
            document = corpus.by_id.get(evidence.doc_id)
            if document is None:
                raise BuilderError(f"{path.name}:{line_no}: unknown doc_id {evidence.doc_id!r}")
            found = _find_quote(document.text, evidence.quote)
            if found is None:
                raise BuilderError(
                    f"{path.name}:{line_no}: quote not found in {evidence.doc_id}: "
                    f"{evidence.quote[:80]!r}"
                )
            spans.append(Span(doc_id=evidence.doc_id, start=found[0], end=found[1]))
        questions.append(
            Question(
                qid=row.id or f"h{line_no:04d}",
                question=row.question,
                answer=row.answer,
                evidence=tuple(spans),
                source="human",
                qtype=row.qtype,
                weight=weight,
            )
        )
    if len({q.qid for q in questions}) != len(questions):
        raise BuilderError(f"{path.name}: duplicate question ids")
    return questions


# -- difficulty --------------------------------------------------------------------


class DifficultyProbe:
    """Rank of the evidence under a plain BM25 retriever over sentence windows."""

    def __init__(self, corpus: Corpus) -> None:
        chunks = chunk_documents(
            corpus.documents, ChunkParams(strategy="sentence_window", size_tokens=128, overlap=0.0)
        )
        self._locator = ChunkLocator(chunks)
        self._bm25 = build_bm25([c.text for c in chunks], BM25Params())

    def rank(self, question: str, evidence: Sequence[Span]) -> int:
        """Worst 1-based rank over the evidence spans (PROBE_DEPTH + 1 if not retrieved)."""
        ids, _ = self._bm25.search(question, PROBE_DEPTH)
        position = {chunk: rank for rank, chunk in enumerate(ids.tolist(), start=1)}
        worst = 0
        for covering in self._locator.coverage(evidence):
            best = min((position[c] for c in covering if c in position), default=PROBE_DEPTH + 1)
            worst = max(worst, best)
        return worst

    def difficulty(self, question: str, evidence: Sequence[Span]) -> Difficulty:
        rank = self.rank(question, evidence)
        if rank <= 1:
            return "easy"
        return "medium" if rank <= 5 else "hard"


# -- allocation --------------------------------------------------------------------


def allocate(total: int, mix: dict[QuestionType, float]) -> dict[QuestionType, int]:
    """Largest-remainder rounding of `total` across the mix."""
    weight = sum(mix.values())
    if total <= 0 or weight <= 0:
        return {qtype: 0 for qtype in mix}
    raw = {qtype: total * share / weight for qtype, share in mix.items()}
    counts = {qtype: math.floor(value) for qtype, value in raw.items()}
    leftovers = sorted(mix, key=lambda q: raw[q] - counts[q], reverse=True)
    for qtype in leftovers[: total - sum(counts.values())]:
        counts[qtype] += 1
    return counts


def _select(
    generated: Sequence[GeneratedQuestion], wanted: dict[QuestionType, int]
) -> list[GeneratedQuestion]:
    """Take `wanted` of each type; a type that falls short is topped up from the others."""
    pools: dict[QuestionType, list[GeneratedQuestion]] = {q: [] for q in wanted}
    for item in generated:
        pools.setdefault(item.qtype, []).append(item)
    chosen = {q: pools[q][: wanted[q]] for q in wanted}
    shortfall = sum(wanted.values()) - sum(len(v) for v in chosen.values())
    for qtype in sorted(pools, key=lambda q: len(pools[q]) - len(chosen.get(q, [])), reverse=True):
        if shortfall <= 0:
            break
        spare = pools[qtype][len(chosen.get(qtype, [])) :][:shortfall]
        chosen.setdefault(qtype, []).extend(spare)
        shortfall -= len(spare)
    return [item for qtype in chosen for item in chosen[qtype]]


# -- the eval set ------------------------------------------------------------------


@dataclass(frozen=True)
class EvalSet:
    opt: tuple[Question, ...]
    cv: tuple[Question, ...]
    manifest: dict[str, Any]
    directory: Path

    def folds(self) -> list[tuple[Question, ...]]:
        n = int(self.manifest["folds"])
        return [tuple(q for q in self.cv if q.fold == k) for k in range(n)]

    @property
    def holdout(self) -> HoldoutVault:
        return HoldoutVault(self.directory)


def _write_jsonl(path: Path, questions: Sequence[Question]) -> str:
    text = "".join(q.model_dump_json() + "\n" for q in questions)
    path.write_text(text, encoding="utf-8")
    return sha256_hex(text)


def _read_jsonl(path: Path) -> tuple[Question, ...]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return tuple(Question.model_validate_json(line) for line in lines if line)


def evalset_dir(workdir: Path) -> Path:
    return workdir / EVALSET_DIR


def build_evalset(
    corpus: Corpus,
    spec: EvalSetSpec,
    workdir: Path,
    generator: QuestionGenerator,
    human_path: Path | None = None,
    n: int | None = None,
    overwrite: bool = False,
) -> EvalSet:
    directory = evalset_dir(workdir)
    vault = HoldoutVault(directory)
    if vault.is_sealed and not overwrite:
        raise BuilderError(
            f"an eval set already exists in {directory}; rebuilding replaces its locked "
            "holdout, so pass --overwrite if you really mean it"
        )
    total = n or spec.n
    rng = random.Random(spec.seed)
    warnings: list[str] = []

    human = load_human_seeds(human_path, corpus, spec.weights["human"]) if human_path else []
    synthetic_target = round(total * spec.synthetic_fraction)
    human_target = total - synthetic_target
    if len(human) > human_target:
        human = rng.sample(sorted(human, key=lambda q: q.qid), human_target)
    elif len(human) < human_target:
        warnings.append(
            f"only {len(human)} human questions for a target of {human_target}; "
            "the rest are synthetic"
        )
        synthetic_target = total - len(human)

    wanted = allocate(synthetic_target, spec.mix)
    # Ask for extra so one starved type can be topped up from the others.
    generous = {qtype: math.ceil(count * 1.5) + 2 for qtype, count in wanted.items()}
    generated = generator.generate(corpus, generous, seed=spec.seed)
    human_questions = {q.question.strip().lower() for q in human}
    generated = [g for g in generated if g.question.strip().lower() not in human_questions]
    selected = _select(generated, wanted)
    made = Counter(item.qtype for item in selected)
    for qtype, count in wanted.items():
        if made[qtype] < count:
            warnings.append(
                f"{qtype}: generated {made[qtype]} of {count} requested; topped up with other types"
            )
    if len(selected) < synthetic_target:
        warnings.append(
            f"generator produced {len(selected)} of {synthetic_target} synthetic questions"
        )

    probe = DifficultyProbe(corpus)
    synthetic = [
        Question(
            qid=f"s{index:04d}",
            question=item.question,
            answer=item.answer,
            evidence=item.evidence,
            source="synthetic",
            qtype=item.qtype,
            difficulty=probe.difficulty(item.question, item.evidence),
            weight=spec.weights["synthetic"],
        )
        for index, item in enumerate(selected, start=1)
    ]
    human = [
        q.model_copy(update={"difficulty": probe.difficulty(q.question, q.evidence)}) for q in human
    ]
    questions = sorted([*human, *synthetic], key=lambda q: q.qid)
    if len(questions) < 10:
        raise BuilderError(f"only {len(questions)} questions; an eval set needs at least 10")

    splits = make_splits(questions, spec.splits, spec.folds, spec.seed)
    leaks = leaked_groups(splits)
    if leaks:  # make_splits assigns whole groups, so this is a bug if it ever fires
        raise BuilderError(f"evidence groups leaked across splits: {sorted(leaks)[:5]}")

    directory.mkdir(parents=True, exist_ok=True)
    hashes = {
        "opt.jsonl": _write_jsonl(directory / "opt.jsonl", splits.opt),
        "cv.jsonl": _write_jsonl(directory / "cv.jsonl", splits.cv),
    }
    vault.seal(splits.holdout, corpus_key=corpus.key, overwrite=overwrite)
    manifest = _manifest(corpus, spec, splits, questions, generator.name, hashes, warnings)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for warning in warnings:
        log.warning("evalset_warning", detail=warning)
    log.info("evalset_built", directory=str(directory), **splits.sizes())
    return EvalSet(splits.opt, splits.cv, manifest, directory)


def _manifest(
    corpus: Corpus,
    spec: EvalSetSpec,
    splits: Splits,
    questions: Sequence[Question],
    generator: str,
    hashes: dict[str, str],
    warnings: list[str],
) -> dict[str, Any]:
    def counts(attr: str) -> dict[str, int]:
        return dict(sorted(Counter(getattr(q, attr) for q in questions).items()))

    return {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "corpus_key": corpus.key,
        "documents": len(corpus),
        "questions": len(questions),
        "generator": generator,
        "seed": spec.seed,
        "folds": spec.folds,
        "splits": splits.sizes(),
        "by_source": counts("source"),
        "by_type": counts("qtype"),
        "by_difficulty": counts("difficulty"),
        "weights": spec.weights,
        "files": hashes,
        "warnings": warnings,
    }


def load_evalset(workdir: Path, corpus: Corpus | None = None) -> EvalSet:
    directory = evalset_dir(workdir)
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        raise BuilderError(f"no eval set in {directory}; run `autorag evalset build` first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, digest in manifest["files"].items():
        if sha256_hex((directory / name).read_text(encoding="utf-8")) != digest:
            raise BuilderError(f"{name} changed since the eval set was built; rebuild it")
    if corpus is not None and manifest["corpus_key"] != corpus.key:
        raise BuilderError(
            "the corpus changed since the eval set was built, so evidence offsets may be "
            "stale; rebuild with `autorag evalset build --overwrite`"
        )
    return EvalSet(
        _read_jsonl(directory / "opt.jsonl"),
        _read_jsonl(directory / "cv.jsonl"),
        manifest,
        directory,
    )


def review_sample(evalset: EvalSet, n: int, seed: int = 0) -> list[Question]:
    """A stratified sample for human review, never drawn from the holdout."""
    pool = sorted([*evalset.opt, *evalset.cv], key=lambda q: q.qid)
    by_type: dict[str, list[Question]] = {}
    for question in pool:
        by_type.setdefault(question.qtype, []).append(question)
    rng = random.Random(seed)
    for bucket in by_type.values():
        rng.shuffle(bucket)
    picked: list[Question] = []
    while len(picked) < min(n, len(pool)):
        for qtype in sorted(by_type):
            if by_type[qtype] and len(picked) < n:
                picked.append(by_type[qtype].pop())
    return picked
