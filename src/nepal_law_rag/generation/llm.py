"""Provider-agnostic LLM client with retries and cost tracking.

Uses the OpenAI-compatible chat completions API, which works with hosted APIs
(OpenAI, Groq, Together, ...) and local servers (vLLM, Ollama, LiteLLM).
Model, base URL and pricing all come from config — never hard-coded.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from nepal_law_rag.config import LLMConfig

logger = logging.getLogger(__name__)


@dataclass
class LLMResult:
    """Completion plus usage accounting."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    model: str = ""
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMError(RuntimeError):
    """Raised when the LLM call fails after retries."""


class LLMClient:
    """Thin async-agnostic wrapper over an OpenAI-compatible endpoint."""

    def __init__(self, config: LLMConfig, api_key: str = "") -> None:
        self.config = config
        self._api_key = api_key
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self._api_key or "missing-key",
                base_url=self.config.base_url,
                timeout=self.config.timeout_s,
                max_retries=0,  # retries handled by tenacity so we can trace attempts
            )
        return self._client

    def cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Cost of one call in USD from configured per-1M pricing."""
        return (
            prompt_tokens / 1_000_000 * self.config.input_cost_per_1m
            + completion_tokens / 1_000_000 * self.config.output_cost_per_1m
        )

    @retry(
        retry=retry_if_exception_type(Exception),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def _complete(self, messages: list[dict[str, str]], **extra: Any) -> Any:
        client = self._get_client()
        return client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            **extra,
        )

    def generate_stream(self, system: str, user: str, on_token: Callable[[str], None]) -> LLMResult:
        """Like ``generate`` but calls ``on_token`` with each text delta as it arrives.

        Only opening the stream is retried: retrying after tokens were delivered
        would show the user duplicated text.
        """
        started = time.perf_counter()
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        parts: list[str] = []
        usage: Any = None
        try:
            stream = self._complete(messages, stream=True, stream_options={"include_usage": True})
            for chunk in stream:
                usage = getattr(chunk, "usage", None) or usage
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    parts.append(delta)
                    on_token(delta)
        except Exception as exc:
            raise LLMError(f"LLM stream failed: {exc}") from exc

        return LLMResult(
            text="".join(parts),
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            latency_ms=(time.perf_counter() - started) * 1000,
            model=self.config.model,
        )

    def generate(self, system: str, user: str) -> LLMResult:
        """Synchronous completion with retry + token accounting."""
        started = time.perf_counter()
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        try:
            response = self._complete(messages)
        except Exception as exc:
            raise LLMError(f"LLM call failed after retries: {exc}") from exc

        text = (response.choices[0].message.content or "") if response.choices else ""
        usage = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        return LLMResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=(time.perf_counter() - started) * 1000,
            model=self.config.model,
        )


class FakeLLMClient(LLMClient):
    """Deterministic client for tests: returns a canned answer, no network."""

    def __init__(self, config: LLMConfig, canned: str = "Canned answer [Test Act §1].") -> None:
        super().__init__(config, api_key="test")
        self.canned = canned
        self.calls: list[list[dict[str, str]]] = []

    def generate(self, system: str, user: str) -> LLMResult:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        self.calls.append(messages)
        return LLMResult(
            text=self.canned,
            prompt_tokens=100,
            completion_tokens=50,
            latency_ms=1.0,
            model=self.config.model,
        )

    def generate_stream(self, system: str, user: str, on_token: Callable[[str], None]) -> LLMResult:
        result = self.generate(system, user)
        for word in result.text.split(" "):
            on_token(word + " ")
        return result


def create_llm_client(config: LLMConfig, api_key: str = "", fake: bool = False) -> LLMClient:
    """LLM factory. ``fake=True`` yields the offline test double."""
    if fake:
        return FakeLLMClient(config)
    return LLMClient(config, api_key=api_key)
