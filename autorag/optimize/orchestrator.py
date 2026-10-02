"""Trial orchestrator: run one config end to end through the cache.

Corpus-level artifacts (chunks, embeddings, index, BM25) are resolved once per
config; per-question artifacts (query vector, retrieval, re-ranking,
generation, judgements) are cached individually, so promoting a trial from 50
to 150 questions only computes the 100 new ones, and changing a late-stage
parameter reuses everything upstream.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autorag.budget import Budget, PriceTable
from autorag.cache.cas import ContentStore
from autorag.corpus import Corpus
from autorag.dsl.compile import PipelineConfig
from autorag.evals import metrics as m
from autorag.evals.judges.base import Judge, Judgement
from autorag.evals.judges.panel import JudgePanel
from autorag.evals.relevance import ChunkLocator
from autorag.finetune.registry import ModelRegistry
from autorag.hashing import combine_keys, sha256_hex
from autorag.llm import LLMClient, is_claude_model
from autorag.log import get_logger
from autorag.stages import chunk as chunk_stage
from autorag.stages import embed as embed_stage
from autorag.stages import generate as generate_stage
from autorag.stages import index as index_stage
from autorag.stages import pack as pack_stage
from autorag.stages import rerank as rerank_stage
from autorag.stages import retrieve as retrieve_stage
from autorag.stages.base import Stage, StageParams
from autorag.types import Chunk, Question

log = get_logger(__name__)


# -- judging as a cached stage -----------------------------------------------------


class JudgeParams(StageParams):
    judge: str


@dataclass(frozen=True)
class JudgeInputs:
    judge: Judge
    question: str
    gold: str
    prediction: str
    context: str


def _run_judge(inputs: JudgeInputs, params: JudgeParams) -> Judgement:
    return inputs.judge.judge(inputs.question, inputs.gold, inputs.prediction, inputs.context)


JUDGE_STAGE: Stage[JudgeInputs, JudgeParams, Judgement] = Stage(
    name="judge", code_version="1", fn=_run_judge
)


# -- results -----------------------------------------------------------------------


@dataclass(frozen=True)
class QuestionResult:
    qid: str
    answer: str
    # Chunk ids (doc#ordinal), first-stage order, then re-ranked order, then prompt order.
    retrieved: tuple[str, ...]
    ranked: tuple[str, ...]
    context: tuple[str, ...]
    metrics: dict[str, float]
    judges: dict[str, float]


@dataclass(frozen=True)
class EvalResult:
    config: PipelineConfig
    results: tuple[QuestionResult, ...]
    summary: dict[str, float]

    def scores(self, metric: str = "answer_correctness") -> dict[str, float]:
        return {r.qid: r.metrics[metric] for r in self.results}


@dataclass(frozen=True)
class Answer:
    """What the deployed pipeline returns for a live query."""

    answer: str
    context: tuple[str, ...]
    latency_ms: float
    cost_usd: float
    model: str


@dataclass
class _Materialised:
    chunks: tuple[Chunk, ...]
    chunk_key: str
    locator: ChunkLocator
    titles: dict[str, str]
    embedder: embed_stage.Embedder | None = None
    dense: index_stage.VectorIndex | None = None
    embed_key: str | None = None
    index_key: str | None = None
    bm25: retrieve_stage.BM25Index | None = None
    bm25_key: str | None = None
    reranker: rerank_stage.Reranker | None = None
    generator: generate_stage.Generator | None = None
    hits: dict[str, bool] = field(default_factory=dict)


class TrialOrchestrator:
    def __init__(
        self,
        corpus: Corpus,
        store: ContentStore,
        registry: ModelRegistry,
        budget: Budget,
        panel: JudgePanel,
        prices: PriceTable,
        judge_weight: float = 0.7,
        reranker_base: str = "lexical",
        llm_client: LLMClient | None = None,
    ) -> None:
        self.corpus = corpus
        self.store = store
        self.registry = registry
        self.budget = budget
        self.panel = panel
        self.prices = prices
        self.judge_weight = judge_weight
        self.reranker_base = reranker_base
        self._client = llm_client
        self._lock = threading.Lock()
        self._materialised: OrderedDict[tuple, _Materialised] = OrderedDict()
        self._models: dict[tuple[str, str], Any] = {}

    # -- resolution ----------------------------------------------------------------

    def resolve(self, config: PipelineConfig) -> PipelineConfig:
        """Pin `ft:*@latest` to concrete versions before anything is hashed."""
        embed_model = self.registry.resolve("embedder", config.embed.model)
        rerank_model = self.registry.resolve(
            "reranker", config.rerank.model, fallback=self.reranker_base
        )
        return config.model_copy(
            update={
                "embed": config.embed.model_copy(update={"model": embed_model}),
                "rerank": config.rerank.model_copy(update={"model": rerank_model}),
            }
        )

    def _model(self, kind: str, name: str, loader: Callable[[], Any]) -> Any:
        with self._lock:
            if (kind, name) not in self._models:
                self._models[(kind, name)] = loader()
            return self._models[(kind, name)]

    # -- corpus-level artifacts ----------------------------------------------------

    def materialise(self, config: PipelineConfig) -> _Materialised:
        retrieve = config.retrieve
        uses_dense = retrieve.mode in ("dense", "hybrid")
        uses_sparse = retrieve.mode in ("bm25", "hybrid")
        memo_key = (
            config.chunk,
            config.embed if uses_dense else None,
            config.index if uses_dense else None,
            retrieve.bm25_params() if uses_sparse else None,
            config.rerank.model,
            config.generate.model,
        )
        with self._lock:
            if memo_key in self._materialised:
                self._materialised.move_to_end(memo_key)
                return self._materialised[memo_key]

        chunked = chunk_stage.STAGE.run(
            self.store, config.chunk, self.corpus.key, lambda: self.corpus.documents
        )
        chunks = chunked.value
        mat = _Materialised(
            chunks=chunks,
            chunk_key=chunked.key,
            locator=ChunkLocator(chunks),
            titles={d.doc_id: d.title for d in self.corpus.documents},
            hits={"chunk": chunked.hit},
        )
        texts = [c.text for c in chunks]

        if uses_dense:
            embedder = self._model(
                "embedder",
                config.embed.model,
                lambda: embed_stage.load_embedder(config.embed.model, self.registry),
            )
            started = time.perf_counter()
            embedded = embed_stage.STAGE.run(
                self.store,
                config.embed,
                combine_keys(chunked.key, embedder.fingerprint),
                lambda: embed_stage.EmbedInputs(texts, embedder),
            )
            if not embedded.hit:
                self.budget.charge_compute(time.perf_counter() - started, "embed corpus")
            index_key = index_stage.STAGE.key(config.index, embedded.key)
            indexed = index_stage.STAGE.run(
                self.store,
                config.index,
                embedded.key,
                lambda: index_stage.IndexInputs(
                    embedded.value, f"autorag_{index_key[:24]}", self.store.root / "vectorstores"
                ),
            )
            mat.embedder = embedder
            mat.dense = self._model(
                "index", indexed.key, lambda: index_stage.open_index(indexed.value, embedded.value)
            )
            mat.embed_key = embedded.key
            mat.index_key = indexed.key
            mat.hits |= {"embed": embedded.hit, "index": indexed.hit}

        if uses_sparse:
            sparse = retrieve_stage.BM25_STAGE.run(
                self.store, retrieve.bm25_params(), chunked.key, lambda: texts
            )
            mat.bm25, mat.bm25_key = sparse.value, sparse.key
            mat.hits["bm25"] = sparse.hit

        mat.reranker = self._model(
            "reranker",
            config.rerank.model,
            lambda: rerank_stage.load_reranker(config.rerank.model, self.registry),
        )
        mat.generator = self._model(
            "generator",
            config.generate.model,
            lambda: generate_stage.load_generator(config.generate.model, self._client),
        )
        with self._lock:
            self._materialised[memo_key] = mat
            while len(self._materialised) > 16:
                self._materialised.popitem(last=False)
        return mat

    # -- per question --------------------------------------------------------------

    def _context_for(
        self, config: PipelineConfig, mat: _Materialised, query: str
    ) -> tuple[list[int], list[int], pack_stage.PackedContext, float, str]:
        """(first-stage ids, re-ranked ids, packed context, latency, retrieval key)."""
        query_hash = sha256_hex(query)
        latency = 0.0
        vector = None
        if mat.dense is not None and mat.embedder is not None:
            embedded = embed_stage.QUERY_STAGE.run(
                self.store,
                config.embed,
                combine_keys(mat.embedder.fingerprint, query_hash),
                lambda: embed_stage.EmbedInputs([query], mat.embedder, "query"),
            )
            vector = embedded.value.vector
            latency += embedded.value.latency_ms
        retrieved = retrieve_stage.STAGE.run(
            self.store,
            config.retrieve,
            combine_keys(mat.index_key or "-", mat.bm25_key or "-", query_hash),
            lambda: retrieve_stage.RetrieveInputs(query, vector, mat.dense, mat.bm25),
            key_params=config.retrieve.cache_params(),
        )
        latency += retrieved.value.latency_ms
        candidates = list(retrieved.value.top(config.retrieve.top_k).ids)

        ranked = candidates
        if mat.reranker is not None and candidates:
            reranked = rerank_stage.STAGE.run(
                self.store,
                config.rerank,
                combine_keys(retrieved.key, str(config.retrieve.top_k), mat.reranker.fingerprint),
                lambda: rerank_stage.RerankInputs(
                    query, [mat.chunks[i].text for i in candidates], mat.reranker
                ),
                key_params={"model": config.rerank.model},
            )
            ranked = [candidates[i] for i in reranked.value.order]
            latency += reranked.value.latency_ms
            if not reranked.hit:
                self.budget.charge_compute(reranked.value.latency_ms / 1000.0, "rerank")

        kept = ranked[: config.rerank.keep]
        passages = [
            pack_stage.Passage(i, mat.chunks[i].text, mat.titles.get(mat.chunks[i].doc_id, ""))
            for i in kept
        ]
        # Content-addressed: any config that packs the same passages for the same
        # query shares the entry, and latency replays exactly from the cache.
        packed = pack_stage.STAGE.run(
            self.store,
            config.pack,
            sha256_hex(
                "\x00".join([query, *(f"{p.index}\x01{p.title}\x01{p.text}" for p in passages)])
            ),
            lambda: pack_stage.PackInputs(query, passages),
        ).value
        latency += packed.latency_ms
        return candidates, ranked, packed, latency, retrieved.key

    def _generate(
        self, config: PipelineConfig, mat: _Materialised, query: str, context: str
    ) -> tuple[generate_stage.Generation, float]:
        assert mat.generator is not None
        upstream = combine_keys(mat.generator.fingerprint, sha256_hex(f"{query}\x00{context}"))
        if is_claude_model(config.generate.model) and not self.store.contains(
            generate_stage.STAGE.key(config.generate, upstream)
        ):
            self.budget.check("generation")
        generated = generate_stage.STAGE.run(
            self.store,
            config.generate,
            upstream,
            lambda: generate_stage.GenerateInputs(query, context, mat.generator),
        )
        gen = generated.value
        cost = self.prices.cost(gen.model, gen.input_tokens, gen.output_tokens)
        if not generated.hit and self.prices.billable(gen.model):
            self.budget.charge_usd(cost, f"generate:{gen.model}")
        return gen, cost

    def _judge(self, question: Question, answer: str, context: str) -> dict[str, Judgement]:
        judgements: dict[str, Judgement] = {}
        digest = sha256_hex("\x00".join([question.question, question.answer, answer, context]))
        for judge in self.panel.judges:
            params = JudgeParams(judge=judge.name)
            upstream = combine_keys(judge.fingerprint, digest)
            if is_claude_model(judge.name) and not self.store.contains(
                JUDGE_STAGE.key(params, upstream)
            ):
                self.budget.check(f"judge {judge.name}")
            judged = JUDGE_STAGE.run(
                self.store,
                params,
                upstream,
                lambda judge=judge: JudgeInputs(
                    judge, question.question, question.answer, answer, context
                ),
            )
            if not judged.hit and self.prices.billable(judged.value.model or judge.name):
                verdict = judged.value
                self.budget.charge_usd(
                    self.prices.cost(
                        verdict.model or judge.name, verdict.input_tokens, verdict.output_tokens
                    ),
                    f"judge:{judge.name}",
                )
            judgements[judge.name] = judged.value
        return judgements

    def run_question(
        self, config: PipelineConfig, mat: _Materialised, question: Question
    ) -> QuestionResult:
        candidates, ranked, packed, latency, _ = self._context_for(config, mat, question.question)
        gen, cost = self._generate(config, mat, question.question, packed.text)
        judgements = self._judge(question, gen.answer, packed.text)
        judge_score, judge_faithfulness = self.panel.combine(list(judgements.values()))

        exact = m.exact_match(gen.answer, question.answer)
        f1 = m.token_f1(gen.answer, question.answer)
        coverage = mat.locator.coverage(question.evidence)
        context_ids = list(packed.chunk_indices)
        metrics = {
            "answer_correctness": self.judge_weight * judge_score
            + (1.0 - self.judge_weight) * max(exact, f1),
            "judge_score": judge_score,
            "exact_match": exact,
            "f1": f1,
            "faithfulness": judge_faithfulness
            if judge_faithfulness is not None
            else m.faithfulness(gen.answer, packed.text),
            "recall_at_k": m.span_recall(candidates, coverage),
            "hit_at_k": m.hit_at_k(candidates, coverage, len(candidates)),
            "context_recall": m.span_recall(context_ids, coverage),
            "ndcg_at_10": m.ndcg_at_k(ranked, coverage, 10),
            "mrr": m.reciprocal_rank(ranked, coverage),
            "latency_ms": latency + gen.latency_ms,
            "cost_usd": cost,
            "context_tokens": float(packed.tokens),
        }
        ids = [c.chunk_id for c in mat.chunks]
        return QuestionResult(
            qid=question.qid,
            answer=gen.answer,
            retrieved=tuple(ids[i] for i in candidates),
            ranked=tuple(ids[i] for i in ranked),
            context=tuple(ids[i] for i in context_ids),
            metrics=metrics,
            judges={name: j.score for name, j in judgements.items()},
        )

    # -- public API ----------------------------------------------------------------

    def evaluate(
        self,
        config: PipelineConfig,
        questions: Sequence[Question],
        progress: Callable[[int, int], None] | None = None,
    ) -> EvalResult:
        resolved = self.resolve(config)
        started = time.perf_counter()
        mat = self.materialise(resolved)
        results = []
        for done, question in enumerate(questions, start=1):
            results.append(self.run_question(resolved, mat, question))
            if progress:
                progress(done, len(questions))
        summary = m.summarise([r.metrics for r in results], [q.weight for q in questions])
        log.debug(
            "config_evaluated",
            questions=len(questions),
            seconds=time.perf_counter() - started,
            correctness=summary.get("answer_correctness", 0.0),
        )
        return EvalResult(resolved, tuple(results), summary)

    def answer(self, config: PipelineConfig, query: str) -> Answer:
        resolved = self.resolve(config)
        mat = self.materialise(resolved)
        _, _, packed, latency, _ = self._context_for(resolved, mat, query)
        gen, cost = self._generate(resolved, mat, query, packed.text)
        ids = [c.chunk_id for c in mat.chunks]
        return Answer(
            answer=gen.answer,
            context=tuple(ids[i] for i in packed.chunk_indices),
            latency_ms=latency + gen.latency_ms,
            cost_usd=cost,
            model=gen.model,
        )

    def ranked_chunks(
        self, config: PipelineConfig, query: str
    ) -> tuple[tuple[Chunk, ...], ChunkLocator, list[int], list[int]]:
        """(chunks, locator, first-stage ids, re-ranked ids) for one query, via the cache."""
        resolved = self.resolve(config)
        mat = self.materialise(resolved)
        candidates, ranked, _, _, _ = self._context_for(resolved, mat, query)
        return mat.chunks, mat.locator, candidates, ranked

    def artifact_keys(self, config: PipelineConfig) -> dict[str, str]:
        """Cache keys of the corpus-level artifacts a config uses, for provenance."""
        mat = self.materialise(self.resolve(config))
        keys = {"chunk": mat.chunk_key}
        for name in ("embed", "index", "bm25"):
            key = getattr(mat, f"{name}_key")
            if key:
                keys[name] = key
        return keys

    def chunk_text(self, config: PipelineConfig, chunk_id: str) -> str:
        """Text of a chunk under a config's chunking, for the failure explorer."""
        mat = self.materialise(self.resolve(config))
        for chunk in mat.chunks:
            if chunk.chunk_id == chunk_id:
                return chunk.text
        return ""


def default_paths(workdir: Path) -> dict[str, Path]:
    return {
        "cache": workdir / "cache",
        "models": workdir / "models",
        "results": workdir / "results.duckdb",
        "spend": workdir / "spend.json",
        "reports": workdir / "reports",
        "exports": workdir / "exports",
    }
