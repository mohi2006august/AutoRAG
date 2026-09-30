# AutoRAG Optimizer: Technical Specification

> A self-optimising RAG system that searches over chunking, embeddings, indexes, re-rankers and prompts, fine-tunes its own retriever and guards against overfitting to its eval set.
>
> **Concepts:** `RAG`, `Embeddings`, `Vector Database`, `Fine Tuning`, `Overfitting`, `Context Window`, `Caches`, `LLMs`

## 1. Tech Stack

| Layer | Choice | Why |
|---|---|---|
| Optimisation | Optuna | TPE + pruning + distributed. |
| RAG components | LlamaIndex-agnostic custom stages | Control. |
| Embeddings/FT | sentence-transformers | Contrastive training. |
| Vector | LanceDB / Qdrant / pgvector adapters | Pluggable. |
| Eval | Custom + Ragas-style metrics | Transparency. |
| Compute | Ray (optional) | Parallel. |

## 2. Repository Layout

```text
autorag/
├── dsl/            # schema.py, compile.py, search_spaces.py
├── stages/         # chunk.py, embed.py, index.py, retrieve.py, rerank.py, pack.py, generate.py
├── cache/          # cas.py (content-addressed store)
├── optimize/       # optuna_runner.py, fidelity.py
├── finetune/       # embedder.py, reranker.py, hard_negatives.py
├── guard/          # splits.py, nested_cv.py, holdout.py
├── evals/          # builder.py, metrics.py, judges/
└── report/
```

## 3. Data Models

```yaml
# pipeline.yaml
stages:
  chunk:
    strategy: {choice: [fixed, sentence_window, heading]}
    size_tokens: {int: [128, 1024], log: true}
    overlap: {float: [0.0, 0.3]}
  embed:
    model: {choice: [bge-base, bge-m3, e5-large, "ft:bge-base@latest"]}
  retrieve:
    mode: {choice: [dense, bm25, hybrid]}
    hybrid_alpha: {float: [0.2, 0.8], when: "mode == 'hybrid'"}
    top_k: {int: [10, 100]}
  rerank:
    model: {choice: [none, bge-reranker-base, "ft:reranker@latest"]}
    keep: {int: [3, 12]}
  pack:
    order: {choice: [score, edges_first]}
    budget_tokens: {int: [1000, 8000]}
objective:
  maximize: answer_correctness
  constraints: {p95_latency_ms: "< 4000", usd_per_1k_queries: "< 5"}
```

## 4. API Surface

| Method | Endpoint / Tool | Purpose |
|---|---|---|
| cli | autorag init --corpus ./docs | Scaffold pipeline.yaml + eval builder. |
| cli | autorag evalset build --n 500 --human seeds.jsonl | Build eval set. |
| cli | autorag optimize --trials 150 --budget-usd 150 | Run optimisation. |
| cli | autorag finetune embedder --from-failures | Fine-tune on mined hard negatives. |
| cli | autorag report && autorag export --best | Report and export. |

## 5. Core Algorithms

### Multi-fidelity search

Hyperband: start many trials on 50 questions, promote the top 1/η to 150, then 500. Combined with a TPE sampler it cuts cost 5–10x vs full evaluation.

### Content-addressed caching

`key = sha256(stage_name, params, upstream_key, code_version)`. Changing re-ranker params reuses chunks, embeddings, index and first-stage retrieval results.

### Eval-overfitting guard

Track `gap = score_opt − score_cv`. Choose the final config with the one-standard-error rule (simplest config within 1 SE of best CV score). The holdout is touched once per release, and access is audited.

### Hard-negative mining

For failed questions, take top-ranked non-relevant chunks as negatives. Filter false negatives with a cross-encoder threshold, then train with MultipleNegativesRankingLoss.

## 6. Configuration

| Variable | Purpose |
|---|---|
| AUTORAG_CACHE_DIR | Artifact cache |
| OPTUNA_STORAGE | Trial DB URL |
| AUTORAG_BUDGET_USD | LLM spend cap |
| JUDGE_MODELS | Comma-separated judge models |

## 7. Testing Strategy

- Cache correctness: same key ⇒ identical artifact; param change ⇒ new key.
- Guard tests with synthetic overfit scenarios.
- Metric parity with reference implementations.
- Tiny-corpus optimisation smoke test in CI.

## 8. Performance Budgets

- Cache hit ≥ 70% across a 150-trial run.
- Low-fidelity trial < 60 s.

## 9. Local Setup

```bash
uv sync
uv run autorag optimize --config examples/pipeline.yaml
uv run optuna-dashboard $OPTUNA_STORAGE
uv run pytest
```
