"""Embedding: turn texts into L2-normalised dense vectors.

Three families of embedder share one protocol:

* `hash-*`   deterministic feature-hashing models. No downloads, no GPU; they
             make the whole optimiser runnable offline and in CI.
* aliases    (`bge-base`, `bge-m3`, `e5-large`, ...) and `st:<hf-id>` load
             sentence-transformers models (needs the `st` extra).
* `ft:*`     fine-tuned versions from the model registry.
"""

from __future__ import annotations

import math
import time
import zlib
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from autorag.finetune.registry import ModelRegistry, is_finetuned
from autorag.hashing import sha256_hex, stable_hash
from autorag.log import get_logger
from autorag.stages.base import Stage, StageParams
from autorag.text import STOPWORDS, words

log = get_logger(__name__)

CODE_VERSION = "1"

TextKind = Literal["query", "document"]


class EmbedParams(StageParams):
    model: str = "hash-1024"


class Embedder(Protocol):
    name: str

    @property
    def dim(self) -> int: ...

    @property
    def fingerprint(self) -> str:
        """Identifies the exact weights, and is folded into every cache key."""
        ...

    def encode(self, texts: Sequence[str], kind: TextKind) -> np.ndarray: ...


class EmbedderError(ValueError):
    pass


def l2_normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.maximum(norms, 1e-12)).astype(np.float32)


# -- feature-hashing embedders -------------------------------------------------


@lru_cache(maxsize=1 << 18)
def _bucket(feature: str, dim: int) -> tuple[int, float]:
    # crc32 rather than hash(): Python string hashing is salted per process.
    digest = zlib.crc32(feature.encode("utf-8"))
    return digest % dim, 1.0 if digest & 0x80000000 else -1.0


@dataclass(frozen=True)
class HashEmbedder:
    """Signed feature hashing over words, word bigrams and character n-grams."""

    name: str
    size: int
    bigrams: bool = True
    char_ngrams: tuple[int, ...] = ()
    stopword_weight: float = 0.15

    @property
    def dim(self) -> int:
        return self.size

    @property
    def fingerprint(self) -> str:
        return stable_hash(
            {
                "kind": "hash",
                "code": CODE_VERSION,
                "size": self.size,
                "bigrams": self.bigrams,
                "char_ngrams": self.char_ngrams,
                "stopword_weight": self.stopword_weight,
            }
        )

    def _features(self, text: str) -> dict[str, float]:
        tokens = words(text)
        counts: Counter[str] = Counter()
        weights: dict[str, float] = {}
        for token in tokens:
            key = f"w:{token}"
            counts[key] += 1
            weights[key] = self.stopword_weight if token in STOPWORDS else 1.0
            for n in self.char_ngrams:
                padded = f"^{token}$"
                for i in range(len(padded) - n + 1):
                    gram = f"c{n}:{padded[i : i + n]}"
                    counts[gram] += 1
                    weights[gram] = 0.3 * weights[key]
        if self.bigrams:
            for left, right in zip(tokens, tokens[1:], strict=False):
                if left in STOPWORDS and right in STOPWORDS:
                    continue
                key = f"b:{left}_{right}"
                counts[key] += 1
                weights[key] = 0.6
        # Sub-linear term frequency keeps long chunks from dominating.
        return {k: weights[k] * (1.0 + math.log(c)) for k, c in counts.items()}

    def encode(self, texts: Sequence[str], kind: TextKind = "document") -> np.ndarray:
        matrix = np.zeros((len(texts), self.size), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature, weight in self._features(text).items():
                index, sign = _bucket(feature, self.size)
                matrix[row, index] += sign * weight
        return l2_normalise(matrix)


HASH_MODELS: dict[str, HashEmbedder] = {
    "hash-256": HashEmbedder(name="hash-256", size=256, bigrams=False),
    "hash-1024": HashEmbedder(name="hash-1024", size=1024, bigrams=True),
    "hash-4096": HashEmbedder(name="hash-4096", size=4096, bigrams=True, char_ngrams=(4,)),
}


@dataclass(frozen=True)
class AdapterEmbedder:
    """A hash embedder with a low-rank residual adapter (LoRA-style):

        e = normalise(h + (h @ down) @ up)

    This is the offline fine-tuning target. `up` starts at zero, so an
    untrained adapter is exactly its base model, and the rank keeps the
    trainable parameters small (2 * dim * rank) relative to a full dim^2 map.
    """

    name: str
    base: HashEmbedder
    down: np.ndarray = field(repr=False)
    up: np.ndarray = field(repr=False)

    @property
    def dim(self) -> int:
        return self.base.dim

    @property
    def rank(self) -> int:
        return int(self.down.shape[1])

    @property
    def fingerprint(self) -> str:
        return stable_hash(
            {
                "kind": "lora-adapter",
                "base": self.base.fingerprint,
                "down": sha256_hex(np.ascontiguousarray(self.down, dtype=np.float32).tobytes()),
                "up": sha256_hex(np.ascontiguousarray(self.up, dtype=np.float32).tobytes()),
            }
        )

    def encode(self, texts: Sequence[str], kind: TextKind = "document") -> np.ndarray:
        h = self.base.encode(texts, kind)
        return l2_normalise(h + (h @ self.down) @ self.up)

    def save(self, directory: Path) -> None:
        np.savez_compressed(directory / "adapter.npz", down=self.down, up=self.up)

    @classmethod
    def load(cls, name: str, base: HashEmbedder, directory: Path) -> AdapterEmbedder:
        with np.load(directory / "adapter.npz") as data:
            return cls(
                name=name,
                base=base,
                down=data["down"].astype(np.float32),
                up=data["up"].astype(np.float32),
            )


# -- sentence-transformers embedders -------------------------------------------

# alias -> (hub id, query prefix, document prefix)
ST_ALIASES: dict[str, tuple[str, str, str]] = {
    "bge-small": (
        "BAAI/bge-small-en-v1.5",
        "Represent this sentence for searching relevant passages: ",
        "",
    ),
    "bge-base": (
        "BAAI/bge-base-en-v1.5",
        "Represent this sentence for searching relevant passages: ",
        "",
    ),
    "bge-large": (
        "BAAI/bge-large-en-v1.5",
        "Represent this sentence for searching relevant passages: ",
        "",
    ),
    "bge-m3": ("BAAI/bge-m3", "", ""),
    "e5-base": ("intfloat/e5-base-v2", "query: ", "passage: "),
    "e5-large": ("intfloat/e5-large-v2", "query: ", "passage: "),
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "", ""),
}
ST_PREFIX = "st:"


def st_model_spec(name: str) -> tuple[str, str, str] | None:
    """(hub id, query prefix, document prefix) for a sentence-transformers model name."""
    if name in ST_ALIASES:
        return ST_ALIASES[name]
    if name.startswith(ST_PREFIX):
        return name[len(ST_PREFIX) :], "", ""
    return None


def import_sentence_transformers() -> Any:
    try:
        import sentence_transformers
    except ImportError as exc:
        raise EmbedderError(
            "this model needs sentence-transformers: install with `uv sync --extra st`"
        ) from exc
    return sentence_transformers


class SentenceTransformerEmbedder:
    def __init__(
        self,
        name: str,
        model_path: str,
        query_prefix: str = "",
        document_prefix: str = "",
        fingerprint: str | None = None,
        batch_size: int = 32,
    ) -> None:
        self.name = name
        self._model_path = model_path
        self._prefixes = {"query": query_prefix, "document": document_prefix}
        self._fingerprint = fingerprint or stable_hash(
            {"kind": "st", "model": model_path, "prefixes": self._prefixes}
        )
        self._batch_size = batch_size
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            st = import_sentence_transformers()
            log.info("embedder_loading", model=self._model_path)
            self._model = st.SentenceTransformer(self._model_path)
        return self._model

    @property
    def dim(self) -> int:
        return int(self._load().get_sentence_embedding_dimension())

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    def encode(self, texts: Sequence[str], kind: TextKind = "document") -> np.ndarray:
        prefix = self._prefixes[kind]
        vectors = self._load().encode(
            [f"{prefix}{t}" for t in texts],
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


# -- resolution ----------------------------------------------------------------


def known_embedder(name: str) -> bool:
    return name in HASH_MODELS or st_model_spec(name) is not None or is_finetuned(name)


def load_embedder(name: str, registry: ModelRegistry | None = None) -> Embedder:
    """Build the embedder for a concrete model name (see `ModelRegistry.resolve`)."""
    if name in HASH_MODELS:
        return HASH_MODELS[name]
    spec = st_model_spec(name)
    if spec is not None:
        hub_id, query_prefix, document_prefix = spec
        return SentenceTransformerEmbedder(name, hub_id, query_prefix, document_prefix)
    if is_finetuned(name):
        if registry is None:
            raise EmbedderError(f"{name!r} needs a model registry")
        version = registry.get("embedder", name)
        directory = registry.path(version)
        if version.backend == "adapter":
            return AdapterEmbedder.load(version.name, HASH_MODELS[version.base], directory)
        if version.backend == "sentence-transformers":
            _, query_prefix, document_prefix = st_model_spec(version.base) or ("", "", "")
            return SentenceTransformerEmbedder(
                version.name,
                str(directory / "model"),
                query_prefix,
                document_prefix,
                fingerprint=version.fingerprint,
            )
        raise EmbedderError(f"unknown embedder backend {version.backend!r} for {name!r}")
    raise EmbedderError(
        f"unknown embedding model {name!r}; use one of {sorted(HASH_MODELS)}, "
        f"{sorted(ST_ALIASES)}, 'st:<hub-id>' or 'ft:<family>@latest'"
    )


# -- stage ---------------------------------------------------------------------


@dataclass(frozen=True)
class EmbedInputs:
    texts: Sequence[str]
    embedder: Embedder
    kind: TextKind = "document"


def embed_texts(inputs: EmbedInputs, params: EmbedParams) -> np.ndarray:
    vectors = inputs.embedder.encode(inputs.texts, inputs.kind)
    vectors.setflags(write=False)  # cached artifacts are shared between trials
    return vectors


STAGE: Stage[EmbedInputs, EmbedParams, np.ndarray] = Stage(
    name="embed", code_version=CODE_VERSION, fn=embed_texts
)


@dataclass(frozen=True)
class QueryEmbedding:
    vector: np.ndarray
    latency_ms: float


def embed_query(inputs: EmbedInputs, params: EmbedParams) -> QueryEmbedding:
    started = time.perf_counter()
    vector = inputs.embedder.encode(inputs.texts, "query")[0]
    return QueryEmbedding(vector=vector, latency_ms=(time.perf_counter() - started) * 1000.0)


QUERY_STAGE: Stage[EmbedInputs, EmbedParams, QueryEmbedding] = Stage(
    name="embed_query", code_version=CODE_VERSION, fn=embed_query
)
