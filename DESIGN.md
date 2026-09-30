# AutoRAG Optimizer: Design Document

> A self-optimising RAG system that searches over chunking, embeddings, indexes, re-rankers and prompts, fine-tunes its own retriever and guards against overfitting to its eval set.
>
> **Concepts:** `RAG`, `Embeddings`, `Vector Database`, `Fine Tuning`, `Overfitting`, `Context Window`, `Caches`, `LLMs`

## 1. Design Principles

- Every improvement must survive the holdout.
- Show parameter importance so humans learn what matters.

## 2. Key User Flows

### Optimise a RAG app

1. Init with corpus.
2. Build eval set and review 20 samples.
3. Set budget.
4. Run optimisation.
5. Review Pareto + holdout check.
6. Export best config.

## 3. Screens & Surfaces

| Screen | What it shows / does |
|---|---|
| Trial dashboard | Best-so-far curve, pruned vs complete trials, spend. |
| Parameter importance | fANOVA bars (e.g. re-ranker, chunk size). |
| Generalisation panel | Opt vs CV vs holdout scores with gap warning. |
| Failure explorer | Questions still failing, with retrieved chunks. |

## 4. Wireframe (Primary Screen)

```text
Best answer-correctness: 0.812 (baseline 0.694, +17%)   spend $97 / $150
Opt 0.824 · CV 0.809 ± 0.012 · Holdout 0.803  ✔ gap within 2 pts
Param importance  rerank ██████████ 0.41  chunk.size ██████ 0.24
                  embed  █████ 0.19       top_k ██ 0.08  pack.order █ 0.05
Winner: heading-chunk 384/0.1 · ft:bge-base · hybrid α=.55 · k=40 · ft-reranker keep 6
```

## 5. Visual Language

| Token | Value |
|---|---|
| Primary accent | `#4F46E5` (indigo-600) |
| Neutral surface | `#0F1117` dark / `#FAFAF9` light |
| Success / Warning / Danger | `#22C55E` / `#F59E0B` / `#EF4444` |
| Type | Inter for UI, JetBrains Mono for code, tokens and numbers |
| Spacing scale | 4 / 8 / 12 / 16 / 24 / 32 px |
| Radius | 8px cards, 6px inputs, full for pills |

## 6. States

| State | Treatment |
|---|---|
| Gap warning | Amber: 'likely overfitting to eval set, simpler config chosen'. |
| Budget exhausted | Best-so-far exported. |

## 7. Accessibility

- WCAG 2.2 AA contrast in both themes; never encode meaning with colour alone (pair with icon or label).
- Full keyboard navigation with visible focus rings; `/` focuses search, `?` opens shortcuts.
- Charts ship with a data-table fallback and `aria-describedby` summaries.
- Respect `prefers-reduced-motion`; streaming text is announced politely via `aria-live`.
