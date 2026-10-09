# AutoRAG Optimizer

> A self-optimising RAG system that searches over chunking, embeddings, indexes, re-rankers and prompts, fine-tunes its own retriever and guards against overfitting to its eval set.

**Concepts:** `RAG`, `Embeddings`, `Vector Database`, `Fine Tuning`, `Overfitting`, `Context Window`, `Caches`, `LLMs`

AutoRAG treats the RAG pipeline as a parameterised program and runs Bayesian/multi-fidelity optimisation over its configuration space, scored by retrieval and generation metrics on a synthetic plus human eval set. It fine-tunes the embedding model and re-ranker on mined hard negatives, keeps an untouched holdout and uses nested cross-validation to detect eval overfitting. Evaluations are cached at every stage so re-running a trial only recomputes what changed. The output is a deployable, versioned pipeline config with a report.

## Docs

| File | Contents |
|---|---|
| [BRAIN.md](BRAIN.md) | Concept primers, research, experiments, decision log |
| [CLAUDE.md](CLAUDE.md) | Instructions for AI coding assistants |
| [DESIGN.md](DESIGN.md) | UX flows, screens, wireframes, visual language |
| [PRD.md](PRD.md) | Problem, users, requirements, metrics, roadmap |
| [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) | Components, data flow, deployment, failure modes |
| [TECHNICAL.md](TECHNICAL.md) | Stack, data models, APIs, algorithms, setup |

