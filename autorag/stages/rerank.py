"""Second-stage re-ranking of retrieved candidates.

* `none`         keep the first-stage order.
* `lexical`      fixed-weight scorer over query/passage match features (offline).
* cross-encoders (`bge-reranker-base`, `st:<hub-id>`) via sentence-transformers.
* `ft:*`         fine-tuned re-rankers from the model registry.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from pydantic import Field

from autorag.finetune.registry import ModelRegistry, is_finetuned
from autorag.hashing import sha256_hex, stable_hash
from autorag.log import get_logger
from autorag.stages.base import Stage, StageParams
from autorag.stages.embed import EmbedderError, import_sentence_transformers
from autorag.text import STOPWORDS, sentence_spans, words

log = get_logger(__name__)

CODE_VERSION = "1"

NO_RERANKER = "none"


class RerankParams(StageParams):
    model: str = NO_RERANKER
    # How many re-ranked passages go on to the context packer.
    keep: int = Field(default=5, ge=1, le=500)


class Reranker(Protocol):
    name: str

    @property
    def fingerprint(self) -> str: ...

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray: ...


# -- match features ------------------------------------------------------------

FEATURE_NAMES = (
    "term_coverage",
    "weighted_coverage",
    "bigram_coverage",
    "best_sentence_coverage",
    "longest_run",
    "proximity",
    "brevity",
)


def _longest_common_run(query: list[str], passage: list[str]) -> int:
    """Length of the longest contiguous token run shared by both sequences."""
    where: dict[str, list[int]] = {}
    for position, token in enumerate(passage):
        where.setdefault(token, []).append(position)
    best = 0
    previous: dict[int, int] = {}  # passage position -> run length ending there
    for token in query:
        current: dict[int, int] = {}
        for position in where.get(token, ()):
            current[position] = previous.get(position - 1, 0) + 1
            best = max(best, current[position])
        previous = current
    return best


def _proximity(positions: dict[str, list[int]]) -> float:
    """Matched terms divided by the smallest window that contains them all."""
    if len(positions) < 2:
        return float(len(positions))
    events = sorted((pos, term) for term, plist in positions.items() for pos in plist)
    need = len(positions)
    best = events[-1][0] - events[0][0] + 1
    have: dict[str, int] = {}
    left = 0
    for pos, term in events:
        have[term] = have.get(term, 0) + 1
        while len(have) == need:
            best = min(best, pos - events[left][0] + 1)
            left_term = events[left][1]
            have[left_term] -= 1
            if not have[left_term]:
                del have[left_term]
            left += 1
    return need / best


def pair_features(query: str, passage: str) -> np.ndarray:
    """Features in [0, 1] describing how well a passage matches a query."""
    q_all = words(query)
    q_terms = [w for w in dict.fromkeys(q_all) if w not in STOPWORDS] or list(dict.fromkeys(q_all))
    p_tokens = words(passage)
    if not q_terms or not p_tokens:
        return np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    p_set = set(p_tokens)
    matched = [t for t in q_terms if t in p_set]

    coverage = len(matched) / len(q_terms)
    # Longer words are rarer on average: a cheap stand-in for idf.
    weighted = sum(len(t) for t in matched) / sum(len(t) for t in q_terms)

    q_bigrams = set(zip(q_all, q_all[1:], strict=False))
    p_bigrams = set(zip(p_tokens, p_tokens[1:], strict=False))
    bigram = len(q_bigrams & p_bigrams) / len(q_bigrams) if q_bigrams else 0.0

    best_sentence = 0.0
    for start, end in sentence_spans(passage):
        sentence = set(words(passage[start:end]))
        best_sentence = max(best_sentence, sum(t in sentence for t in q_terms) / len(q_terms))

    run = _longest_common_run(q_all, p_tokens) / len(q_all)

    positions: dict[str, list[int]] = {}
    for pos, token in enumerate(p_tokens):
        if token in matched:
            positions.setdefault(token, []).append(pos)
    proximity = min(1.0, _proximity(positions)) * coverage

    brevity = min(1.0, 64.0 / len(p_tokens))
    return np.array(
        [coverage, weighted, bigram, best_sentence, run, proximity, brevity], dtype=np.float32
    )


def feature_matrix(query: str, passages: Sequence[str]) -> np.ndarray:
    if not passages:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
    return np.stack([pair_features(query, p) for p in passages])


# -- rerankers -----------------------------------------------------------------


@dataclass(frozen=True)
class FeatureReranker:
    """Linear scorer over `pair_features`. `lexical` is the hand-set instance;
    fine-tuning learns the weights by logistic regression on hard negatives."""

    name: str
    weights: np.ndarray = field(repr=False)
    bias: float = 0.0

    @property
    def fingerprint(self) -> str:
        return stable_hash(
            {
                "kind": "feature",
                "code": CODE_VERSION,
                "features": FEATURE_NAMES,
                "weights": sha256_hex(np.asarray(self.weights, dtype=np.float32).tobytes()),
                "bias": self.bias,
            }
        )

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        logits = feature_matrix(query, passages) @ self.weights + self.bias
        return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)

    def save(self, directory: Path) -> None:
        payload = {
            "features": list(FEATURE_NAMES),
            "weights": [float(w) for w in self.weights],
            "bias": float(self.bias),
        }
        (directory / "weights.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, name: str, directory: Path) -> FeatureReranker:
        payload = json.loads((directory / "weights.json").read_text(encoding="utf-8"))
        if tuple(payload["features"]) != FEATURE_NAMES:
            raise EmbedderError(
                f"{name!r} was trained on a different feature set; re-run fine-tuning"
            )
        return cls(
            name=name,
            weights=np.asarray(payload["weights"], dtype=np.float32),
            bias=float(payload["bias"]),
        )


LEXICAL = FeatureReranker(
    name="lexical",
    weights=np.array([1.0, 1.0, 1.5, 1.5, 1.0, 0.5, 0.1], dtype=np.float32),
    bias=-3.0,
)

CROSS_ENCODER_ALIASES = {
    "bge-reranker-base": "BAAI/bge-reranker-base",
    "bge-reranker-large": "BAAI/bge-reranker-large",
    "bge-reranker-v2-m3": "BAAI/bge-reranker-v2-m3",
    "ms-marco-minilm": "cross-encoder/ms-marco-MiniLM-L-6-v2",
}


def cross_encoder_hub_id(name: str) -> str | None:
    if name in CROSS_ENCODER_ALIASES:
        return CROSS_ENCODER_ALIASES[name]
    return name[3:] if name.startswith("st:") else None


class CrossEncoderReranker:
    def __init__(self, name: str, model_path: str, fingerprint: str | None = None) -> None:
        self.name = name
        self._model_path = model_path
        self._fingerprint = fingerprint or stable_hash(
            {"kind": "cross-encoder", "model": model_path}
        )
        self._model: Any = None

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    def _load(self) -> Any:
        if self._model is None:
            st = import_sentence_transformers()
            log.info("reranker_loading", model=self._model_path)
            self._model = st.CrossEncoder(self._model_path)
        return self._model

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        scores = self._load().predict([(query, p) for p in passages], show_progress_bar=False)
        return np.asarray(scores, dtype=np.float32)


def known_reranker(name: str) -> bool:
    return (
        name in (NO_RERANKER, LEXICAL.name)
        or cross_encoder_hub_id(name) is not None
        or is_finetuned(name)
    )


def load_reranker(name: str, registry: ModelRegistry | None = None) -> Reranker | None:
    """Build the re-ranker for a concrete model name; `none` yields None."""
    if name == NO_RERANKER:
        return None
    if name == LEXICAL.name:
        return LEXICAL
    hub_id = cross_encoder_hub_id(name)
    if hub_id is not None:
        return CrossEncoderReranker(name, hub_id)
    if is_finetuned(name):
        if registry is None:
            raise EmbedderError(f"{name!r} needs a model registry")
        version = registry.get("reranker", name)
        directory = registry.path(version)
        if version.backend == "feature-lr":
            return FeatureReranker.load(version.name, directory)
        if version.backend == "cross-encoder":
            return CrossEncoderReranker(
                version.name, str(directory / "model"), fingerprint=version.fingerprint
            )
        raise EmbedderError(f"unknown reranker backend {version.backend!r} for {name!r}")
    raise EmbedderError(
        f"unknown re-ranker {name!r}; use 'none', 'lexical', one of "
        f"{sorted(CROSS_ENCODER_ALIASES)}, 'st:<hub-id>' or 'ft:<family>@latest'"
    )


# -- stage ---------------------------------------------------------------------


@dataclass(frozen=True)
class RerankInputs:
    query: str
    passages: Sequence[str]
    reranker: Reranker


@dataclass(frozen=True)
class Reranking:
    """`order[i]` is the position in the candidate list of the i-th best passage."""

    order: tuple[int, ...]
    scores: tuple[float, ...]
    latency_ms: float


def rerank(inputs: RerankInputs, params: RerankParams) -> Reranking:
    started = time.perf_counter()
    scores = inputs.reranker.score(inputs.query, inputs.passages)
    # Stable on ties: the first-stage order decides.
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
    return Reranking(
        order=tuple(order),
        scores=tuple(float(scores[i]) for i in order),
        latency_ms=(time.perf_counter() - started) * 1000.0,
    )


STAGE: Stage[RerankInputs, RerankParams, Reranking] = Stage(
    name="rerank", code_version=CODE_VERSION, fn=rerank
)
