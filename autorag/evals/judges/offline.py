"""Deterministic judges that need no LLM.

Two judges with different failure modes, so the panel's agreement check means
something even offline: `lexical` rewards the gold answer's words; `semantic`
compares character-level embeddings, so it tolerates rephrasing but is fooled
by superficially similar text.
"""

from __future__ import annotations

import numpy as np

from autorag.evals.judges.base import Judgement
from autorag.evals.metrics import faithfulness, is_abstention, token_f1, token_recall
from autorag.hashing import stable_hash
from autorag.stages.embed import HASH_MODELS
from autorag.text import count_tokens, sentence_spans

CODE_VERSION = "1"


class LexicalJudge:
    """Gold-token recall, discounted when the answer buries it in a long reply."""

    name = "lexical"

    @property
    def fingerprint(self) -> str:
        return stable_hash({"judge": self.name, "code": CODE_VERSION})

    def judge(self, question: str, gold: str, prediction: str, context: str) -> Judgement:
        if is_abstention(prediction):
            return Judgement(self.name, 0.0, faithfulness=1.0, rationale="abstained")
        recall = token_recall(prediction, gold)
        # Long answers are allowed to carry some supporting detail, not a dump of the context.
        allowance = 3 * count_tokens(gold) + 40
        verbosity = min(1.0, allowance / max(1, count_tokens(prediction)))
        score = max(token_f1(prediction, gold), recall * verbosity)
        return Judgement(
            self.name,
            float(score),
            faithfulness=faithfulness(prediction, context),
            rationale=f"recall={recall:.2f} verbosity={verbosity:.2f}",
        )


class SemanticJudge:
    """Best cosine between the gold answer and any gold-sized window of the
    prediction, rescaled to [0, 1]. Windows keep a correct short answer inside
    a longer sentence from being diluted by the surrounding words."""

    name = "semantic"
    # Cosines below FLOOR count as unrelated; above CEIL as equivalent.
    FLOOR, CEIL = 0.25, 0.75

    def __init__(self) -> None:
        self._embedder = HASH_MODELS["hash-4096"]

    @property
    def fingerprint(self) -> str:
        return stable_hash(
            {
                "judge": self.name,
                "code": CODE_VERSION,
                "embedder": self._embedder.fingerprint,
                "range": [self.FLOOR, self.CEIL],
            }
        )

    def judge(self, question: str, gold: str, prediction: str, context: str) -> Judgement:
        if is_abstention(prediction):
            return Judgement(self.name, 0.0, rationale="abstained")
        tokens = prediction.split()
        width = max(3, 2 * len(gold.split()))
        step = max(1, width // 2)
        windows = [
            " ".join(tokens[i : i + width]) for i in range(0, max(1, len(tokens) - width + 1), step)
        ]
        windows += [prediction[s:e] for s, e in sentence_spans(prediction)]
        vectors = self._embedder.encode([gold, *(windows or [prediction])])
        cosine = float(np.max(vectors[1:] @ vectors[0]))
        score = min(1.0, max(0.0, (cosine - self.FLOOR) / (self.CEIL - self.FLOOR)))
        return Judgement(self.name, score, rationale=f"cosine={cosine:.2f}")
