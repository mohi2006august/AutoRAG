"""Claude client shared by the LLM generator, judges and question generator.

Everything here is optional: the offline backends never import `anthropic`.
Credentials come from the environment (ANTHROPIC_API_KEY or an `ant auth login`
profile); nothing is read from config files.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Protocol

from autorag.log import get_logger

log = get_logger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# USD per million tokens (input, output).
CLAUDE_PRICES: dict[str, tuple[float, float]] = {
    "claude-fable-5-1": (10.0, 50.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5": (1.0, 5.0),
}
# Models whose safety classifiers can decline a request; on these we opt into
# server-side fallback so a decline is retried on Anthropic's recommended model.
_FALLBACK_MODELS = frozenset(
    {"claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
)
# Haiku 4.5 rejects `output_config.effort`.
_NO_EFFORT_MODELS = frozenset({"claude-haiku-4-5"})


class LLMError(RuntimeError):
    pass


class LLMRefusal(LLMError):
    """The model (and any fallback) declined the request."""


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    truncated: bool = False


class LLMClient(Protocol):
    def complete(
        self,
        model: str,
        system: str,
        user: str,
        max_tokens: int,
        effort: str | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMResponse: ...


def is_claude_model(name: str) -> bool:
    return name.startswith("claude-")


class AnthropicClient:
    """Thin wrapper over the Anthropic SDK's Messages API."""

    def __init__(self, client: Any | None = None) -> None:
        if client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise LLMError(
                    "Claude models need the Anthropic SDK: install with `uv sync --extra anthropic`"
                ) from exc
            client = anthropic.Anthropic()
        self._client = client

    def complete(
        self,
        model: str,
        system: str,
        user: str,
        max_tokens: int,
        effort: str | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        import anthropic

        output_config: dict[str, Any] = {}
        if effort and model not in _NO_EFFORT_MODELS:
            output_config["effort"] = effort
        if json_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": json_schema}
        request: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        if output_config:
            request["output_config"] = output_config

        started = time.perf_counter()
        try:
            if model in _FALLBACK_MODELS:
                response = self._client.beta.messages.create(
                    betas=[FALLBACK_BETA], fallbacks="default", **request
                )
            else:
                response = self._client.messages.create(**request)
        except anthropic.NotFoundError as exc:
            raise LLMError(f"unknown Claude model {model!r}: {exc.message}") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError(f"rate limited after retries: {exc.message}") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Claude API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"could not reach the Claude API: {exc}") from exc
        latency_ms = (time.perf_counter() - started) * 1000.0

        if response.stop_reason == "refusal":
            category = getattr(response.stop_details, "category", None)
            raise LLMRefusal(f"{model} declined the request (category={category})")
        text = "".join(block.text for block in response.content if block.type == "text")
        return LLMResponse(
            text=text.strip(),
            # With fallbacks enabled this is the model that actually answered.
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            latency_ms=latency_ms,
            truncated=response.stop_reason == "max_tokens",
        )


@lru_cache(maxsize=1)
def default_client() -> LLMClient:
    return AnthropicClient()


def parse_json(response: LLMResponse) -> dict[str, Any]:
    try:
        parsed = json.loads(response.text)
    except json.JSONDecodeError as exc:
        raise LLMError(f"{response.model} returned invalid JSON: {response.text[:200]!r}") from exc
    if not isinstance(parsed, dict):
        raise LLMError(f"{response.model} returned JSON that is not an object")
    return parsed
