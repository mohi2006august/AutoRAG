# AutoRAG Optimizer: Brain

> Second brain for this project: concepts, mental models, research, ideas and decisions. Keep it messy and alive.

## 1. Why This Project

It moves RAG from vibes to engineering: hyper-parameter optimisation, representation learning, caching for compute efficiency and statistical rigour against overfitting, all in one system.

## 2. Concept Primers

### RAG

Retrieval-Augmented Generation: fetch relevant passages from an external corpus at query time and put them in the prompt so the LLM answers from evidence instead of memory.

- **Chunking**: Splitting documents into retrievable units (fixed tokens, sentence windows, semantic or structure-aware splits).
- **Hybrid retrieval**: Combining sparse (BM25) and dense (embedding) search, usually merged with Reciprocal Rank Fusion.
- **Re-ranking**: A cross-encoder rescoring the top-k candidates for precision before they reach the prompt.
- **Grounding / faithfulness**: Whether every claim in the answer is supported by a retrieved passage.

> **Mental model:** Retrieval sets the ceiling and generation sets the floor. If the right chunk never gets retrieved, no prompt can save the answer, so measure recall@k before tuning prompts.

### Embeddings

Dense vector representations where geometric closeness reflects semantic similarity; the backbone of search, clustering, recommendation and RAG.

- **Contrastive training**: Pulling positive pairs together and pushing negatives apart (e.g. InfoNCE).
- **Matryoshka embeddings**: Vectors whose prefixes are themselves usable lower-dimensional embeddings.
- **Anisotropy**: Embeddings crowding into a narrow cone, which hurts cosine similarity spread.
- **Embedding drift**: Distribution shift in vectors over time or after a model upgrade.

> **Mental model:** An embedding model is an opinion about what 'similar' means. Benchmarks like MTEB are a starting point, so evaluate on your own queries.

### Vector Database

A datastore optimised for storing high-dimensional vectors and answering approximate nearest-neighbour (ANN) queries, usually with metadata filtering.

- **ANN index**: HNSW (graph), IVF (clustered lists), PQ (compressed codes), DiskANN (SSD-resident graph).
- **Recall@k**: Fraction of true k nearest neighbours returned; the quality side of the speed trade-off.
- **Filtered search**: Applying metadata predicates pre-, post- or in-graph during traversal.
- **Distance metric**: Cosine, dot product or L2; must match how the embeddings were trained.

> **Mental model:** Every ANN index trades recall, latency, memory and build time against each other. Pick two to optimise and measure the other two.

### Fine Tuning

Continuing training of a pre-trained model on task- or domain-specific data to change its behaviour, style or knowledge.

- **SFT**: Supervised fine-tuning on prompt → ideal response pairs.
- **DPO / preference tuning**: Optimising directly on chosen-vs-rejected pairs without a separate reward model.
- **Catastrophic forgetting**: Losing general capabilities while specialising.
- **PEFT**: Parameter-efficient methods (LoRA, adapters, prefix tuning) that train a small fraction of weights.

> **Mental model:** Fine-tune for form (format, tone, task behaviour). Retrieve for facts. Data quality beats data quantity almost every time.

### Overfitting

When a model fits noise or specifics of the training set so closely that it performs worse on unseen data; train loss keeps dropping while validation loss rises.

- **Generalisation gap**: Difference between training and validation/test performance.
- **Regularisation**: Weight decay, dropout, data augmentation, early stopping, smaller capacity.
- **Memorisation**: Verbatim reproduction of training examples; measured with canaries or extraction probes.
- **Data leakage**: Test information leaking into training, which hides overfitting behind inflated scores.

> **Mental model:** A low training loss is a claim. The held-out set is the evidence. Always keep a test set you never tune against.

### Context Window

The maximum number of tokens (prompt plus output) a model can attend to in one call. Everything the model 'knows' about the task at inference time must fit inside it.

- **Lost in the middle**: Models attend less reliably to information buried mid-context than at the start or end.
- **Compaction**: Summarising or pruning older turns so long sessions fit the budget.
- **KV cache**: Stored attention keys/values; grows linearly with context length and dominates memory.
- **Needle-in-a-haystack**: Eval that plants a fact at varying depths to test long-context recall.

> **Mental model:** Context is a budget, not a bucket. More tokens cost more money and latency and can dilute attention, so curate what goes in.

### Caches

Storing results of expensive operations for reuse. In LLM systems this means exact response caches, semantic caches, embedding caches, and provider-side prompt/KV caching.

- **Hit ratio**: Fraction of requests served from cache; the core ROI metric.
- **Semantic cache**: Returns a cached answer if a new query is similar enough (embedding distance < threshold).
- **Prompt caching**: Provider reuses computed KV for a repeated prompt prefix, cutting cost and latency.
- **Invalidation / TTL**: When cached answers become stale; famously one of the two hard problems.

> **Mental model:** A cache is a bet that the future looks like the past. A wrong semantic cache hit costs more than a miss, so tune thresholds for precision.

### LLMs

Large Language Models: transformer networks trained on large text corpora to predict the next token, then aligned (SFT and RLHF/RLAIF) to follow instructions and use tools.

- **Prompting**: System prompts, few-shot examples, structured outputs, tool use.
- **Sampling**: Temperature, top-p and max tokens shape determinism and length.
- **Evals**: Task-specific test sets plus LLM-as-judge with calibrated rubrics.
- **Routing**: Sending each request to the cheapest model that meets its quality bar.

> **Mental model:** Treat the LLM as a probabilistic component. Wrap it with evals, guardrails, retries and observability, the same way you would a flaky network dependency.

## 3. What I Want to Learn

- [ ] Bayesian and multi-fidelity optimisation.
- [ ] Contrastive fine-tuning with hard negatives.
- [ ] Eval-set overfitting and holdout governance.
- [ ] Designing content-addressed pipeline caches.

## 4. Reading & Research List

- Akiba et al., *Optuna* (2019)
- Li et al., *Hyperband* (2018)
- Khattab et al., *DSPy* (2023)
- Karpukhin et al., *Dense Passage Retrieval* (2020)
- Cawley & Talbot, *On Over-fitting in Model Selection* (2010)

## 5. Experiments to Run

| # | Hypothesis | How to test |
|---|---|---|
| 1 | Re-ranker choice dominates chunk size in importance | fANOVA across 3 corpora. |
| 2 | Fine-tuned embedder beats larger off-the-shelf model | bge-base-ft vs bge-large. |
| 3 | Without holdout governance, reported gains shrink 40% in production | Replay on real traffic. |

## 6. Ideas Backlog

- Prompt optimisation stage.
- Query-type routing to different pipelines.
- Multi-objective (quality, cost, latency) Pareto export.

## 7. Decision Log

| Date | Decision | Reason |
|---|---|---|
| 2026-09-30 | Offline-first backends: hash embedders, BM25, a lexical re-ranker, an extractive generator, and lexical + semantic judges. Real models (sentence-transformers, Claude) are optional extras. | The whole optimiser, its tests and CI run with no GPU, downloads or API key. Real models plug into the same stage protocols. |
| 2026-09-30 | Evidence is stored as character spans, not chunk ids. | Relevance must survive every chunking a trial proposes; a chunk counts as relevant if it covers at least half of a span. |
| 2026-09-30 | Content-addressed cache: SQLite for small artifacts, files for large ones; per-question artifacts cached individually. | Hyperband promotion (50 → 150 questions) only computes the new questions, and late-stage changes reuse everything upstream. |
| 2026-10-01 | Retrieval is cached at `candidate_depth` and sliced to `top_k` afterwards. | Changing `top_k` alone is then a cache hit, which lifts the cache hit rate across trials. |
| 2026-10-02 | One-standard-error rule | Prefers simpler configs that generalise. |
| 2026-10-02 | Locked holdout: one audited access per release, with the candidates (winner, simpler fallback, baseline) declared up front. | Prevents silent overfitting through repeated peeking; the fallback swap needs no second look. |
| 2026-10-02 | Gaps are reported raw and baseline-adjusted; verdicts use the adjusted gap. | On the example, the untuned baseline scored 0.17 lower on CV than on opt from split difficulty alone. A raw gap would have blamed the search for that. |
| 2026-10-02 | Multi-label iterative stratification for splits (source, type, difficulty and stratum together). | Balancing only the 18 fine strata left 36% human questions in opt against 48% in CV. All marginals now land within about 3 points. |
| 2026-10-02 | Bulk-insert per-question results into DuckDB as one JSON parameter. | Row-wise binding probed for pandas on every value: 4.0 s → 0.36 s per trial. |
| 2026-10-02 | Optuna 5 `Trial.set_constraint` instead of `constraints_func`. | `constraints_func` is deprecated in Optuna 5; constraints are set once, at the trial's final rung. |

## 8. Scratchpad

- _Dump raw thoughts, links and half-formed ideas here._
