"""Everything a command needs, built once from pipeline.yaml.

Locations come from the spec's `workdir`, overridable by the environment:

    AUTORAG_CACHE_DIR   artifact cache         (default <workdir>/cache)
    OPTUNA_STORAGE      trial database URL     (default sqlite:///<workdir>/optuna.db)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from autorag.budget import Budget, PriceTable
from autorag.cache.cas import ContentStore
from autorag.corpus import Corpus, load_corpus
from autorag.dsl.compile import CompiledPipeline, compile_pipeline
from autorag.dsl.schema import PipelineSpec, load_spec
from autorag.evals.builder import EvalSet, load_evalset
from autorag.evals.judges.panel import JudgePanel
from autorag.finetune.registry import ModelRegistry
from autorag.hashing import stable_hash
from autorag.llm import LLMClient
from autorag.optimize.orchestrator import TrialOrchestrator
from autorag.optimize.results import ResultsStore


@dataclass
class Workspace:
    spec: PipelineSpec
    compiled: CompiledPipeline
    corpus: Corpus
    workdir: Path
    store: ContentStore
    registry: ModelRegistry
    budget: Budget
    prices: PriceTable
    panel: JudgePanel
    orchestrator: TrialOrchestrator
    results: ResultsStore
    storage_url: str

    @classmethod
    def open(
        cls, spec: PipelineSpec | Path | str, llm_client: LLMClient | None = None
    ) -> Workspace:
        if not isinstance(spec, PipelineSpec):
            spec = load_spec(spec)
        workdir = spec.workdir_path
        workdir.mkdir(parents=True, exist_ok=True)
        corpus = load_corpus(spec.corpus_path)
        store = ContentStore(Path(os.environ.get("AUTORAG_CACHE_DIR") or workdir / "cache"))
        registry = ModelRegistry(workdir / "models")
        budget = Budget(spec.budget.usd, spec.budget.gpu_hours, state_path=workdir / "spend.json")
        prices = PriceTable(spec.pricing)
        panel = JudgePanel.from_names(spec.judges, llm_client)
        orchestrator = TrialOrchestrator(
            corpus,
            store,
            registry,
            budget,
            panel,
            prices,
            judge_weight=spec.judge_weight,
            reranker_base=spec.finetune.reranker_base,
            llm_client=llm_client,
        )
        storage = (
            os.environ.get("OPTUNA_STORAGE") or f"sqlite:///{(workdir / 'optuna.db').as_posix()}"
        )
        return cls(
            spec=spec,
            compiled=compile_pipeline(spec),
            corpus=corpus,
            workdir=workdir,
            store=store,
            registry=registry,
            budget=budget,
            prices=prices,
            panel=panel,
            orchestrator=orchestrator,
            results=ResultsStore(workdir / "results.duckdb"),
            storage_url=storage,
        )

    @property
    def study_name(self) -> str:
        """Stable per (search space, objective, corpus): re-running resumes the same study."""
        if self.spec.optimizer.study_name:
            return self.spec.optimizer.study_name
        identity = {
            "stages": {s: {k: v for k, v in p.items()} for s, p in self.spec.stages.items()},
            "objective": self.spec.objective,
            "corpus": self.corpus.key,
            "judges": self.spec.judges,
            "complexity_penalty": self.spec.guard.complexity_penalty,
        }
        return f"autorag-{stable_hash(identity)[:12]}"

    def evalset(self) -> EvalSet:
        return load_evalset(self.workdir, self.corpus)

    @property
    def reports_dir(self) -> Path:
        return self.workdir / "reports"

    @property
    def exports_dir(self) -> Path:
        return self.workdir / "exports"

    def close(self) -> None:
        self.results.close()
        self.store.close()
