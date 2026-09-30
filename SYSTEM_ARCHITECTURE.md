# AutoRAG Optimizer: System Architecture

> A self-optimising RAG system that searches over chunking, embeddings, indexes, re-rankers and prompts, fine-tunes its own retriever and guards against overfitting to its eval set.
>
> **Concepts:** `RAG`, `Embeddings`, `Vector Database`, `Fine Tuning`, `Overfitting`, `Context Window`, `Caches`, `LLMs`

## 1. High-Level View

An orchestrator samples configurations from the optimiser, materialises the pipeline stage by stage with a content-addressed cache, evaluates on the optimisation split and records results. Fine-tuning jobs produce new embedder/re-ranker candidates that join the search space. A governance module guards the holdout.

```mermaid
flowchart LR
  CORP[(Corpus)] --> EB[Eval Set Builder<br/>synthetic + human]
  EB --> SPLIT[Splits: opt · CV folds · locked holdout]
  OPT[Optimizer<br/>TPE + Hyperband] --> ORC[Trial Orchestrator]
  ORC --> CH[Chunker] --> EMB[Embedder] --> IDX[Vector Index]
  IDX --> RET[Hybrid Retrieval] --> RR[Re-ranker] --> CTX[Context Packer] --> GEN[LLM Generator]
  GEN --> EVAL[Evaluator<br/>retrieval + answer metrics]
  EVAL --> OPT
  CACHE[(Content-addressed Cache)] --- CH & EMB & IDX & RET & GEN
  FT[Fine-tune Jobs<br/>embedder · re-ranker] --> EMB & RR
  EVAL --> GOV[Overfitting Guard<br/>nested CV · holdout]
  GOV --> REP[Report + Best Config]
```

## 2. Components

| Component | Responsibility |
|---|---|
| Pipeline DSL | Stages with parameters and search spaces; compiled into a DAG. |
| Trial orchestrator | Runs a config; resolves each stage output from cache by hash(inputs, params). |
| Optimiser | Optuna TPE sampler with Hyperband pruner (fidelity = eval subset size). |
| Evaluator | Recall@k, nDCG, faithfulness, answer correctness (judge + exact), latency, $ cost. |
| Fine-tuner | sentence-transformers MNRL loss with hard negatives; cross-encoder fine-tune. |
| Overfitting guard | Tracks opt vs CV vs holdout; penalises complexity; controls holdout access. |
| Reporter | Pareto (quality vs cost vs latency), parameter importance, config diff. |

## 3. Request / Data Flow

1. Build eval set: 60% synthetic, 40% human; stratify; split into opt/CV/holdout.
2. Optimiser proposes config → orchestrator executes stages (cache hits skip work).
3. Low-fidelity eval (50 q) → prune bad trials → high-fidelity (full opt set).
4. Every N trials: mine hard negatives from failures → fine-tune embedder/re-ranker → add as candidates.
5. Final: top-5 configs evaluated on CV folds; winner evaluated once on locked holdout.
6. Export config + artifacts + report.

## 4. Data Stores

| Store | Holds | Why |
|---|---|---|
| Object store / local disk | Cached artifacts keyed by hash | Dedupe expensive work. |
| Optuna RDB (Postgres) | Trials and params | Resume + parallel workers. |
| DuckDB | Per-question eval results | Analysis. |

## 5. Deployment Topology

- Workers on a GPU box or Ray cluster.
- Exported pipeline deploys to any RAG runtime (e.g. CiteSure).

## 6. Scaling Strategy

- Parallel trials via Optuna distributed storage.
- Embedding jobs batched on GPU; LLM calls through a caching gateway.

## 7. Security & Privacy

- Corpus stays in customer environment.
- Holdout access logged; only the governance module can read it.

## 8. Observability

- Trial progress, best score over time, cache hit rate, spend.

## 9. Failure Modes

| Failure | Detection | Response |
|---|---|---|
| Opt–holdout gap > threshold | Guard | Reject winner; prefer simpler config within 1 SE (one-standard-error rule). |
| Budget exhausted | Spend tracker | Stop and report best-so-far. |
