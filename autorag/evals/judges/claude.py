"""LLM-as-judge with a fixed rubric, via Claude structured outputs."""

from __future__ import annotations

from autorag.evals.judges.base import Judgement
from autorag.evals.metrics import is_abstention
from autorag.hashing import stable_hash
from autorag.llm import LLMClient, LLMError, default_client, parse_json
from autorag.log import get_logger

log = get_logger(__name__)

RUBRIC_VERSION = "1"

_SYSTEM = """You grade answers produced by a retrieval-augmented QA system.

Correctness (0-4) compares the predicted answer with the reference answer:
4 = fully correct and complete; 3 = correct but missing a minor detail;
2 = partially correct; 1 = mostly wrong but on topic; 0 = wrong, empty or "I don't know".
Do not reward extra detail that is absent from the reference unless it is accurate.

Faithfulness (0-4) checks the predicted answer against the retrieved context only:
4 = every claim is supported by the context; 0 = the main claim is unsupported.
Grade faithfulness even when the answer is wrong."""

_SCHEMA = {
    "type": "object",
    "properties": {
        "correctness": {"type": "integer", "enum": [0, 1, 2, 3, 4]},
        "faithfulness": {"type": "integer", "enum": [0, 1, 2, 3, 4]},
        "rationale": {"type": "string"},
    },
    "required": ["correctness", "faithfulness", "rationale"],
    "additionalProperties": False,
}


class ClaudeJudge:
    def __init__(self, model: str, client: LLMClient | None = None) -> None:
        self.name = model
        self._client = client

    @property
    def fingerprint(self) -> str:
        return stable_hash({"judge": self.name, "rubric": RUBRIC_VERSION, "system": _SYSTEM})

    def judge(self, question: str, gold: str, prediction: str, context: str) -> Judgement:
        if is_abstention(prediction):
            return Judgement(self.name, 0.0, faithfulness=1.0, rationale="abstained")
        user = (
            f"Question:\n{question}\n\nReference answer:\n{gold}\n\n"
            f"Predicted answer:\n{prediction}\n\nRetrieved context:\n{context}"
        )
        client = self._client or default_client()
        try:
            response = client.complete(
                model=self.name,
                system=_SYSTEM,
                user=user,
                max_tokens=4096,
                effort="low",
                json_schema=_SCHEMA,
            )
            grade = parse_json(response)
        except LLMError as exc:
            # Surfaced, not swallowed: the panel records the judge as missing.
            log.error("judge_failed", judge=self.name, error=str(exc))
            raise
        return Judgement(
            judge=self.name,
            score=grade["correctness"] / 4.0,
            faithfulness=grade["faithfulness"] / 4.0,
            rationale=grade["rationale"],
            model=response.model,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
        )
