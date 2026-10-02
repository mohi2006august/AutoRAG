"""Contrastive fine-tuning of the embedder on mined hard negatives (FR-05).

Loss: MultipleNegativesRankingLoss. Each query must score its positive above
every other positive in the batch (in-batch negatives) and above its own
mined hard negatives.

* Hash embedders get a low-rank residual adapter trained in numpy (Adam,
  weight decay, early stopping on held-out questions). Offline and fast.
* sentence-transformers models are trained with the library's own trainer
  and MNRL loss (needs the `st` extra).

A new version is registered only if it beats its base on held-out questions;
fine-tuning that does not help is discarded rather than shipped.
"""

from __future__ import annotations

import math
import shutil
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from autorag.finetune.hard_negatives import TrainingExample
from autorag.finetune.registry import ModelRegistry, is_finetuned, parse_finetuned
from autorag.log import get_logger
from autorag.stages.embed import (
    HASH_MODELS,
    AdapterEmbedder,
    Embedder,
    EmbedderError,
    HashEmbedder,
    SentenceTransformerEmbedder,
    import_sentence_transformers,
    l2_normalise,
    load_embedder,
    st_model_spec,
)

log = get_logger(__name__)

MNRL_SCALE = 20.0  # sentence-transformers' default similarity scale


@dataclass(frozen=True)
class FineTuneResult:
    kind: str
    base: str
    accepted: bool
    version: str | None
    examples: int
    validation_examples: int
    before: dict[str, float]
    after: dict[str, float]
    seconds: float
    history: list[dict[str, float]] = field(default_factory=list)
    reason: str = ""

    @property
    def delta(self) -> dict[str, float]:
        return {k: self.after.get(k, 0.0) - v for k, v in self.before.items()}


# -- evaluation ----------------------------------------------------------------------


def ranking_metrics(
    embedder: Embedder, examples: Sequence[TrainingExample], pool: Sequence[str]
) -> dict[str, float]:
    """Rank each example's positive among the whole chunk pool by cosine similarity."""
    if not examples:
        return {"ndcg_at_10": 0.0, "mrr": 0.0, "recall_at_10": 0.0}
    corpus = embedder.encode(list(pool), "document")
    queries = embedder.encode([e.query for e in examples], "query")
    index = {text: i for i, text in enumerate(pool)}
    ndcg = mrr = recall = 0.0
    for row, example in enumerate(examples):
        target = index.get(example.positive)
        if target is None:
            continue
        scores = corpus @ queries[row]
        rank = 1 + int(np.sum(scores > scores[target]))
        mrr += 1.0 / rank
        if rank <= 10:
            ndcg += 1.0 / math.log2(rank + 1)
            recall += 1.0
    n = len(examples)
    return {"ndcg_at_10": ndcg / n, "mrr": mrr / n, "recall_at_10": recall / n}


# -- numpy LoRA adapter --------------------------------------------------------------


@dataclass
class _Adam:
    lr: float
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    step: int = 0
    moments: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    def update(self, name: str, param: np.ndarray, grad: np.ndarray) -> None:
        m, v = self.moments.get(name, (np.zeros_like(param), np.zeros_like(param)))
        m = self.beta1 * m + (1 - self.beta1) * grad
        v = self.beta2 * v + (1 - self.beta2) * grad * grad
        self.moments[name] = (m, v)
        m_hat = m / (1 - self.beta1**self.step)
        v_hat = v / (1 - self.beta2**self.step)
        param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def _project(
    h: np.ndarray, down: np.ndarray, up: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward pass: (e, z, ||z||) for z = h + h·down·up and e = z / ||z||."""
    z = h + (h @ down) @ up
    norm = np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    return z / norm, z, norm


def _normalise_backward(grad_e: np.ndarray, e: np.ndarray, norm: np.ndarray) -> np.ndarray:
    return (grad_e - e * np.sum(e * grad_e, axis=1, keepdims=True)) / norm


def mnrl_loss_and_grads(
    hq: np.ndarray,
    hc: np.ndarray,
    down: np.ndarray,
    up: np.ndarray,
    scale: float = MNRL_SCALE,
) -> tuple[float, np.ndarray, np.ndarray]:
    """MNRL over candidates `hc` whose first len(hq) rows are the positives.

    Returns (loss, d_loss/d_down, d_loss/d_up). Exposed for a gradient check.
    """
    eq, _, nq = _project(hq, down, up)
    ec, _, nc = _project(hc, down, up)
    logits = scale * eq @ ec.T
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    b = hq.shape[0]
    loss = float(-np.mean(np.log(probs[np.arange(b), np.arange(b)] + 1e-12)))

    grad_logits = probs
    grad_logits[np.arange(b), np.arange(b)] -= 1.0
    grad_logits /= b
    grad_eq = scale * grad_logits @ ec
    grad_ec = scale * grad_logits.T @ eq
    gq = _normalise_backward(grad_eq, eq, nq)
    gc = _normalise_backward(grad_ec, ec, nc)

    grad_up = (hq @ down).T @ gq + (hc @ down).T @ gc
    grad_down = hq.T @ (gq @ up.T) + hc.T @ (gc @ up.T)
    return loss, grad_down, grad_up


def train_adapter(
    base: HashEmbedder,
    train: Sequence[TrainingExample],
    validation: Sequence[TrainingExample],
    pool: Sequence[str],
    rank: int = 32,
    epochs: int = 20,
    learning_rate: float = 0.01,
    weight_decay: float = 1e-4,
    batch_size: int = 16,
    patience: int = 3,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, float]]]:
    rng = np.random.default_rng(seed)
    dim = base.dim
    down = (rng.normal(size=(dim, rank)) / math.sqrt(dim)).astype(np.float32)
    up = np.zeros((rank, dim), dtype=np.float32)

    hq_all = base.encode([e.query for e in train], "query")
    hp_all = base.encode([e.positive for e in train], "document")
    negatives = [(i, n) for i, e in enumerate(train) for n in e.negatives]
    hn_all = (
        base.encode([n for _, n in negatives], "document")
        if negatives
        else np.zeros((0, dim), np.float32)
    )
    owner = np.array([i for i, _ in negatives], dtype=np.int64)

    def evaluate(d: np.ndarray, u: np.ndarray) -> float:
        candidate = AdapterEmbedder("candidate", base, d, u)
        return ranking_metrics(candidate, validation or train, pool)["ndcg_at_10"]

    optimiser = _Adam(lr=learning_rate)
    best = (evaluate(down, up), down.copy(), up.copy())
    history = [{"epoch": 0.0, "loss": float("nan"), "val_ndcg_at_10": best[0]}]
    stale = 0
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(train))
        losses = []
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            if len(batch) < 2:
                continue
            mask = np.isin(owner, batch)
            hc = np.concatenate([hp_all[batch], hn_all[mask]])
            loss, grad_down, grad_up = mnrl_loss_and_grads(hq_all[batch], hc, down, up)
            optimiser.step += 1
            optimiser.update("down", down, grad_down + weight_decay * down)
            optimiser.update("up", up, grad_up + weight_decay * up)
            losses.append(loss)
        score = evaluate(down, up)
        history.append(
            {
                "epoch": float(epoch),
                "loss": float(np.mean(losses)) if losses else float("nan"),
                "val_ndcg_at_10": score,
            }
        )
        if score > best[0] + 1e-6:
            best, stale = (score, down.copy(), up.copy()), 0
        else:
            stale += 1
            if stale >= patience:
                break
    return best[1], best[2], history


# -- sentence-transformers -----------------------------------------------------------


def _train_sentence_transformer(
    hub_id: str,
    query_prefix: str,
    document_prefix: str,
    train: Sequence[TrainingExample],
    out_dir: Path,
    epochs: int,
    learning_rate: float,
    seed: int,
) -> None:
    st = import_sentence_transformers()
    try:
        from datasets import Dataset
    except ImportError as exc:
        raise EmbedderError("fine-tuning sentence-transformers needs `uv sync --extra st`") from exc
    rows: dict[str, list[str]] = {"anchor": [], "positive": [], "negative": []}
    for example in train:
        for negative in example.negatives:
            rows["anchor"].append(query_prefix + example.query)
            rows["positive"].append(document_prefix + example.positive)
            rows["negative"].append(document_prefix + negative)
    model = st.SentenceTransformer(hub_id)
    args = st.SentenceTransformerTrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=16,
        learning_rate=learning_rate,
        warmup_ratio=0.1,
        seed=seed,
        save_strategy="no",
        report_to="none",
        logging_steps=50,
    )
    trainer = st.SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_dict(rows),
        loss=st.losses.MultipleNegativesRankingLoss(model),
    )
    trainer.train()
    model.save(str(out_dir / "model"))
    shutil.rmtree(out_dir / "checkpoints", ignore_errors=True)


# -- entry point ---------------------------------------------------------------------


def _family_and_base(name: str, registry: ModelRegistry) -> tuple[str, str]:
    """`ft:hash-4096@latest` -> ("hash-4096", "hash-4096"); a plain name is its own family."""
    if is_finetuned(name):
        family, _ = parse_finetuned(name)
        return family, family
    return name, name


def finetune_embedder(
    name: str,
    train: Sequence[TrainingExample],
    validation: Sequence[TrainingExample],
    pool: Sequence[str],
    registry: ModelRegistry,
    rank: int = 32,
    epochs: int = 20,
    learning_rate: float = 0.01,
    st_epochs: int = 1,
    st_learning_rate: float = 2e-5,
    seed: int = 0,
) -> FineTuneResult:
    """Fine-tune the base of `name` and register it if it beats the base on validation."""
    started = time.perf_counter()
    family, base_name = _family_and_base(name, registry)
    base = load_embedder(base_name, registry)
    holdout = list(validation) or list(train)
    before = ranking_metrics(base, holdout, pool)
    if len(train) < 4:
        return FineTuneResult(
            "embedder",
            base_name,
            False,
            None,
            len(train),
            len(validation),
            before,
            before,
            time.perf_counter() - started,
            reason="fewer than 4 training examples",
        )

    version_number, directory = registry.allocate("embedder", family)
    history: list[dict[str, float]] = []
    try:
        if isinstance(base, HashEmbedder):
            down, up = None, None
            down, up, history = train_adapter(
                base,
                train,
                validation,
                pool,
                rank=rank,
                epochs=epochs,
                learning_rate=learning_rate,
                seed=seed,
            )
            tuned: Embedder = AdapterEmbedder(f"ft:{family}@v{version_number:04d}", base, down, up)
            tuned.save(directory)  # type: ignore[union-attr]
            backend = "adapter"
        elif isinstance(base, SentenceTransformerEmbedder) and st_model_spec(base_name):
            hub_id, query_prefix, document_prefix = st_model_spec(base_name)  # type: ignore[misc]
            _train_sentence_transformer(
                hub_id,
                query_prefix,
                document_prefix,
                train,
                directory,
                st_epochs,
                st_learning_rate,
                seed,
            )
            tuned = SentenceTransformerEmbedder(
                f"ft:{family}@v{version_number:04d}",
                str(directory / "model"),
                query_prefix,
                document_prefix,
            )
            backend = "sentence-transformers"
        else:
            raise EmbedderError(f"don't know how to fine-tune {base_name!r}")
        after = ranking_metrics(tuned, holdout, pool)
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)
        raise

    accepted = after["ndcg_at_10"] > before["ndcg_at_10"] + 1e-6
    version = None
    if accepted:
        record = registry.commit(
            "embedder",
            family,
            version_number,
            backend=backend,
            base=base_name,
            fingerprint=tuned.fingerprint,
            metrics={f"before_{k}": v for k, v in before.items()}
            | {f"after_{k}": v for k, v in after.items()},
            training={"examples": len(train), "validation": len(validation), "rank": rank},
        )
        version = record.name
    else:
        shutil.rmtree(directory, ignore_errors=True)
    result = FineTuneResult(
        "embedder",
        base_name,
        accepted,
        version,
        len(train),
        len(validation),
        before,
        after,
        time.perf_counter() - started,
        history,
        reason="" if accepted else "no improvement on held-out questions",
    )
    log.info(
        "embedder_finetuned",
        base=base_name,
        accepted=accepted,
        version=version or "-",
        ndcg_before=before["ndcg_at_10"],
        ndcg_after=after["ndcg_at_10"],
    )
    return result


def hash_base(name: str) -> HashEmbedder | None:
    return HASH_MODELS.get(name)


def normalise_rows(matrix: np.ndarray) -> np.ndarray:
    return l2_normalise(matrix)
