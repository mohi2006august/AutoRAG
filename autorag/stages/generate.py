"""Answer generation from the packed context.

* `extractive`  offline generator: returns the context sentence(s) that best
                match the question. Deterministic and free, so the optimiser
                runs end to end without an LLM.
* `claude-*`    Claude via the Anthropic SDK (needs the `anthropic` extra).

The prompt template is a searchable parameter like any other.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Literal, Protocol

from pydantic import Field

from autorag.hashing import stable_hash
from autorag.llm import LLMClient, LLMRefusal, default_client, is_claude_model
from autorag.log import get_logger
from autorag.stages.base import Stage, StageParams
from autorag.text import content_words, count_tokens, is_heading, sentence_spans, words

log = get_logger(__name__)

CODE_VERSION = "1"

EXTRACTIVE = "extractive"
NO_ANSWER = "I don't know."

_BLOCK_SPLIT_RE = re.compile(r"\n\n(?=\[\d+\])")
_BLOCK_HEADER_RE = re.compile(r"^\[(\d+)\][^\n]*\n?")

_BASE_SYSTEM = (
    "You answer questions using only the numbered passages the user provides. "
    "The passages come from a retrieval system and some may be irrelevant. "
    f"If the passages do not contain the answer, reply exactly: {NO_ANSWER}"
)
PROMPTS: dict[str, str] = {
    "concise": (
        f"{_BASE_SYSTEM}\n\nGive the shortest complete answer: a phrase or a single "
        "sentence, with no preamble and no mention of the passages."
    ),
    "cited": (
        f"{_BASE_SYSTEM}\n\nAnswer in one or two sentences, then cite the passage "
        "numbers you relied on in square brackets, for example [2]."
    ),
    "thorough": (
        f"{_BASE_SYSTEM}\n\nAnswer fully in up to three sentences, including the "
        "supporting detail from the passages that a reader would need to trust it."
    ),
}


class GenerateParams(StageParams):
    model: str = EXTRACTIVE
    prompt: Literal["concise", "cited", "thorough"] = "concise"
    # Reasoning effort for Claude models; ignored by the extractive generator.
    effort: Literal["low", "medium", "high"] = "low"
    max_output_tokens: int = Field(default=4096, ge=256, le=64_000)


@dataclass(frozen=True)
class Generation:
    answer: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    refused: bool = False


class Generator(Protocol):
    name: str

    @property
    def fingerprint(self) -> str: ...

    def generate(self, question: str, context: str, params: GenerateParams) -> Generation: ...


def user_message(question: str, context: str) -> str:
    return f"Passages:\n\n{context}\n\nQuestion: {question}"


# -- extractive ----------------------------------------------------------------


def _candidate_sentences(context: str) -> list[tuple[int, str]]:
    """(passage number, sentence) for every answer-worthy sentence in the context."""
    candidates: list[tuple[int, str]] = []
    for block in _BLOCK_SPLIT_RE.split(context):
        header = _BLOCK_HEADER_RE.match(block)
        number = int(header.group(1)) if header else 0
        body = block[header.end() :] if header else block
        for start, end in sentence_spans(body):
            sentence = body[start:end]
            if is_heading(sentence) or len(words(sentence)) < 4:
                continue
            candidates.append((number, sentence))
    return candidates


class ExtractiveGenerator:
    name = EXTRACTIVE

    @property
    def fingerprint(self) -> str:
        return stable_hash({"kind": "extractive", "code": CODE_VERSION})

    def generate(self, question: str, context: str, params: GenerateParams) -> Generation:
        started = time.perf_counter()
        candidates = _candidate_sentences(context)
        query_terms = set(content_words(question))
        sentence_terms = [set(words(sentence)) for _, sentence in candidates]

        # Terms that appear in few context sentences discriminate best.
        weights = {
            term: math.log(1.0 + len(candidates) / sum(term in st for st in sentence_terms))
            for term in query_terms
            if any(term in st for st in sentence_terms)
        }
        total = sum(weights.values())
        scored = sorted(
            (
                (sum(weights[t] for t in query_terms & terms if t in weights), -position)
                for position, terms in enumerate(sentence_terms)
            ),
            reverse=True,
        )
        wanted = 2 if params.prompt == "thorough" else 1
        picked = [-neg for score, neg in scored[:wanted] if total and score > 0]
        if not picked:
            answer = NO_ANSWER
        else:
            answer = " ".join(candidates[i][1] for i in sorted(picked))
            if params.prompt == "cited":
                answer = f"{answer} [{candidates[picked[0]][0]}]"
        return Generation(
            answer=answer,
            model=self.name,
            input_tokens=count_tokens(PROMPTS[params.prompt])
            + count_tokens(user_message(question, context)),
            output_tokens=count_tokens(answer),
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )


# -- Claude --------------------------------------------------------------------


class ClaudeGenerator:
    def __init__(self, model: str, client: LLMClient | None = None) -> None:
        self.name = model
        self._client = client

    @property
    def fingerprint(self) -> str:
        return stable_hash({"kind": "claude", "model": self.name, "prompts": PROMPTS})

    def generate(self, question: str, context: str, params: GenerateParams) -> Generation:
        client = self._client or default_client()
        try:
            response = client.complete(
                model=self.name,
                system=PROMPTS[params.prompt],
                user=user_message(question, context),
                max_tokens=params.max_output_tokens,
                effort=params.effort,
            )
        except LLMRefusal as exc:
            # A declined question scores as unanswered rather than failing the trial.
            log.warning("generation_refused", model=self.name, reason=str(exc))
            return Generation(NO_ANSWER, self.name, 0, 0, 0.0, refused=True)
        if response.truncated:
            log.warning(
                "generation_truncated", model=self.name, max_tokens=params.max_output_tokens
            )
        return Generation(
            answer=response.text or NO_ANSWER,
            model=response.model,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            latency_ms=response.latency_ms,
        )


def known_generator(name: str) -> bool:
    return name == EXTRACTIVE or is_claude_model(name)


def load_generator(name: str, client: LLMClient | None = None) -> Generator:
    if name == EXTRACTIVE:
        return ExtractiveGenerator()
    if is_claude_model(name):
        return ClaudeGenerator(name, client)
    raise ValueError(f"unknown generator {name!r}; use 'extractive' or a Claude model id")


# -- stage ---------------------------------------------------------------------


@dataclass(frozen=True)
class GenerateInputs:
    question: str
    context: str
    generator: Generator


def generate(inputs: GenerateInputs, params: GenerateParams) -> Generation:
    return inputs.generator.generate(inputs.question, inputs.context, params)


STAGE: Stage[GenerateInputs, GenerateParams, Generation] = Stage(
    name="generate", code_version=CODE_VERSION, fn=generate
)
