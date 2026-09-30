# AutoRAG Optimizer: Product Requirements Document

> A self-optimising RAG system that searches over chunking, embeddings, indexes, re-rankers and prompts, fine-tunes its own retriever and guards against overfitting to its eval set.
>
> **Concepts:** `RAG`, `Embeddings`, `Vector Database`, `Fine Tuning`, `Overfitting`, `Context Window`, `Caches`, `LLMs`

## 1. Overview

AutoRAG treats the RAG pipeline as a parameterised program and runs Bayesian/multi-fidelity optimisation over its configuration space, scored by retrieval and generation metrics on a synthetic plus human eval set. It fine-tunes the embedding model and re-ranker on mined hard negatives, keeps an untouched holdout and uses nested cross-validation to detect eval overfitting. Evaluations are cached at every stage so re-running a trial only recomputes what changed. The output is a deployable, versioned pipeline config with a report.

## 2. Problem Statement

RAG has dozens of interacting knobs (chunk size, overlap, embedding model, index params, hybrid weights, re-ranker, top-k, context order, prompt). Teams tune them by hand on a few examples, overfit to those examples and ship systems that regress on real traffic. There's no rigorous, automated way to optimise a RAG pipeline end to end.

## 3. Target Users & Personas

| Persona | Needs |
|---|---|
| RAG engineer | Stop hand-tuning; get a defensible best config. |
| ML lead | Wants evidence the improvement generalises. |
| Platform team | Standard optimisation workflow across many RAG apps. |

## 4. Goals

- +15% answer correctness over a strong hand-tuned baseline.
- Holdout score within 2 pts of optimisation score (no eval overfitting).
- Full optimisation run < 8 GPU-hours for a 50k-doc corpus through caching.

## 5. Non-Goals

- Building a new vector DB.
- Optimising non-RAG agents in v1.

## 6. User Stories

- As a RAG engineer, I point AutoRAG at my corpus and 200 labelled questions and get the best config after 150 trials.
- As an ML lead, I see optimisation vs holdout scores side by side and a warning when they diverge.
- As an engineer, AutoRAG fine-tunes bge-base on my domain and shows +9 nDCG@10.

## 7. Functional Requirements

| ID | Priority | Feature | Description |
|---|---|---|---|
| FR-01 | P0 | Pipeline DSL | Declarative YAML of stages with typed search spaces. |
| FR-02 | P0 | Eval set builder | Synthetic QA from corpus + human seed set; difficulty stratification. |
| FR-03 | P0 | Optimiser | Optuna TPE + Hyperband multi-fidelity (small subset first). |
| FR-04 | P0 | Stage-level caching | Content-addressed cache for chunks, embeddings, indexes, retrieval results, LLM outputs. |
| FR-05 | P1 | Retriever fine-tuning | Contrastive fine-tune of embedder with hard negatives; re-ranker fine-tune. |
| FR-06 | P1 | Overfitting guard | Nested CV, locked holdout, eval-set rotation, complexity penalty. |
| FR-07 | P1 | Context-window optimisation | Tune top-k, compression and ordering against token budget and cost. |
| FR-08 | P2 | Online tuning | Bandit selection among top-3 configs on live feedback. |

## 8. Non-Functional Requirements

- Reproducible trials (seeded, cached artifacts hashed).
- Budget caps (GPU hours, $ LLM spend).
- Pluggable vector DBs (pgvector, Qdrant, LanceDB).

## 9. Success Metrics

| Metric | Target |
|---|---|
| Answer correctness gain vs baseline | ≥ +15% |
| Opt–holdout gap | ≤ 2 pts |
| Cache hit rate across trials | ≥ 70% |
| Cost per optimisation run | ≤ $150 LLM spend |

## 10. Release Plan

| Phase | Scope |
|---|---|
| M1 | Pipeline DSL + eval builder + grid/random search + caching. |
| M2 | TPE + Hyperband + report. |
| M3 | Embedder/re-ranker fine-tuning. |
| M4 | Overfitting guard + holdout governance. |
| M5 | Online bandit tuning. |

## 11. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Optimising to LLM-judge quirks | Multiple judges, human-labelled calibration subset, judge-agreement checks. |
| Synthetic questions unrepresentative | Weight human/real-traffic questions higher; stratify by query type. |
| Cost blow-up | Multi-fidelity + caching + budget caps. |

## 12. Open Questions

- Treat the prompt as a searchable parameter (DSPy-style optimisation) or keep it fixed?
