# CLAUDE.md: AutoRAG Optimizer

Guidance for Claude Code (and other AI assistants) working in this project.

## Project Summary

A self-optimising RAG system that searches over chunking, embeddings, indexes, re-rankers and prompts, fine-tunes its own retriever and guards against overfitting to its eval set. AutoRAG treats the RAG pipeline as a parameterised program and runs Bayesian/multi-fidelity optimisation over its configuration space, scored by retrieval and generation metrics on a synthetic plus human eval set. It fine-tunes the embedding model and re-ranker on mined hard negatives, keeps an untouched holdout and uses nested cross-validation to detect eval overfitting. Evaluations are cached at every stage so re-running a trial only recomputes what changed. The output is a deployable, versioned pipeline config with a report.

## Read First

- `PRD.md`: what we are building and why; requirement IDs (FR-xx) are referenced in commits.
- `SYSTEM_ARCHITECTURE.md`: components, data flow and failure modes.
- `TECHNICAL.md`: stack, data models, APIs and algorithms.
- `DESIGN.md`: UX flows, screens and visual tokens.
- `BRAIN.md`: concept primers, experiments and the decision log.

## Commands

| Command | What it does |
|---|---|
| `uv sync` | Install |
| `uv run autorag optimize --config examples/pipeline.yaml` | Optimise |
| `uv run optuna-dashboard $OPTUNA_STORAGE` | Live trial dashboard |
| `uv run pytest` | Tests |

## Code Conventions

- Stages are pure functions of (inputs, params); any side effects go through the cache API.
- Never read holdout outside `guard/holdout.py`.
- Keep functions small and typed; no silent `except`. Log with structured fields.
- Every new feature references its FR-ID in the PR description and ships with tests.
- Secrets only come from environment variables. Never hard-code keys or commit `.env`.

## Gotchas

- Bump `code_version` in a stage when its logic changes, or stale cache entries will be reused.
- Synthetic questions generated from a chunk make that chunk trivially retrievable, so mix in paraphrased and multi-hop questions.

## When Unsure

- Prefer the simplest design that satisfies the PRD; record bigger trade-offs in `BRAIN.md` → Decision Log.
- Run the eval / benchmark suite before claiming a quality or performance improvement.
- Ask before adding a new paid dependency, external service or data store.
