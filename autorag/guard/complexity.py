"""How much machinery a config uses (FR-06 complexity penalty).

Used three ways: as an optional penalty on the objective, to pick the
simplest config within one standard error of the best, and to choose the
fallback when a winner fails the holdout. Simpler configs cost less, run
faster, and have fewer knobs that could have been fitted to eval quirks.

The weights are a documented heuristic, not a law; every term is in [0, 1].
"""

from __future__ import annotations

from autorag.dsl.compile import PipelineConfig
from autorag.finetune.registry import is_finetuned

WEIGHTS = {
    "reranker": 0.25,
    "finetuned_embedder": 0.15,
    "finetuned_reranker": 0.15,
    "hybrid": 0.15,
    "top_k": 0.10,
    "context_budget": 0.10,
    "compression": 0.05,
    "overlap": 0.05,
}
_BUDGET_SCALE = 8000.0


def complexity_terms(config: PipelineConfig) -> dict[str, float]:
    retrieve, rerank, pack = config.retrieve, config.rerank, config.pack
    return {
        "reranker": float(rerank.model != "none"),
        "finetuned_embedder": float(is_finetuned(config.embed.model)),
        "finetuned_reranker": float(is_finetuned(rerank.model)),
        "hybrid": float(retrieve.mode == "hybrid"),
        "top_k": retrieve.top_k / retrieve.candidate_depth,
        "context_budget": min(1.0, pack.budget_tokens / _BUDGET_SCALE),
        "compression": float(pack.compression != "none"),
        "overlap": min(1.0, config.chunk.overlap / 0.3),
    }


def complexity(config: PipelineConfig) -> float:
    terms = complexity_terms(config)
    return round(sum(WEIGHTS[name] * value for name, value in terms.items()), 6)
