"""LLM client for the inner inference harness.

A self-contained async client over the OpenAI-compatible Chat Completions API
with concurrency limiting, call/usage counting, and exponential-backoff retry.
This is used by the inner inference harness to run NER inference under a
candidate prompt. (The outer optimizer uses the Anthropic Messages API
directly — see ``dhop.optimizer.optimizer_agent``.)
"""

from __future__ import annotations

import asyncio
import os
from typing import Any, List, Optional

import httpx
from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)


def _normalize_base_url(base_url: str) -> str:
    """Ensure the base URL ends with the ``/v1`` OpenAI path."""
    normalized = base_url.rstrip("/")
    if normalized.lower().endswith("/v1"):
        return normalized
    return f"{normalized}/v1"


def _extract_message_text(message: Any) -> str:
    """Return the assistant text, tolerating providers that place content under
    ``reasoning_content`` / ``reasoning`` (e.g. llama.cpp)."""
    content = getattr(message, "content", None)
    if isinstance(content, str) and content.strip():
        return content
    for attr_name in ("reasoning_content", "reasoning"):
        reasoning = getattr(message, attr_name, None)
        if isinstance(reasoning, str) and reasoning.strip():
            return reasoning
    return ""


def _usage_to_dict(usage: Any) -> dict:
    """Normalize an OpenAI-compatible usage object into a plain dict."""
    if usage is None:
        return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    get = usage.get if isinstance(usage, dict) else lambda key, default=None: getattr(usage, key, default)
    input_tokens = get("prompt_tokens", None)
    if input_tokens is None:
        input_tokens = get("input_tokens", 0)
    output_tokens = get("completion_tokens", None)
    if output_tokens is None:
        output_tokens = get("output_tokens", 0)
    total_tokens = get("total_tokens", None)
    if total_tokens is None:
        total_tokens = int(input_tokens or 0) + int(output_tokens or 0)
    return {
        "input_tokens": int(input_tokens or 0),
        "output_tokens": int(output_tokens or 0),
        "total_tokens": int(total_tokens or 0),
    }


def _make_retry_kwargs(max_retries: int, base_delay: float):
    return dict(
        stop=stop_after_attempt(max_retries + 1),
        wait=wait_exponential(multiplier=base_delay, min=base_delay, max=120),
        retry=retry_if_exception_type(
            (APIConnectionError, APIError, APITimeoutError, InternalServerError, RateLimitError)
        ),
        reraise=True,
    )


class _CallCounter:
    """Async-safe call counter tracking attempts, successes and token usage."""

    def __init__(self):
        self._attempts = 0
        self._successes = 0
        self._failures = 0
        self._in_flight = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._total_tokens = 0

    def snapshot(self) -> dict:
        return {
            "attempts": self._attempts,
            "successes": self._successes,
            "failures": self._failures,
            "in_flight": self._in_flight,
            "input_tokens": self._input_tokens,
            "output_tokens": self._output_tokens,
            "total_tokens": self._total_tokens,
        }

    def reset(self):
        self._attempts = 0
        self._successes = 0
        self._failures = 0
        self._in_flight = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._total_tokens = 0

    def mark_attempt(self):
        self._attempts += 1
        self._in_flight += 1

    def mark_success(self, usage: dict):
        self._in_flight = max(0, self._in_flight - 1)
        self._successes += 1
        self._input_tokens += int(usage.get("input_tokens", 0) or 0)
        self._output_tokens += int(usage.get("output_tokens", 0) or 0)
        self._total_tokens += int(usage.get("total_tokens", 0) or 0)

    def mark_failure(self):
        self._in_flight = max(0, self._in_flight - 1)
        self._failures += 1


class AsyncLLMClient:
    """Async OpenAI-compatible client with a bounded concurrency semaphore."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        concurrency: int = 50,
        temperature: float = 0.0,
        max_tokens: Optional[int] = 8192,
        enable_thinking: bool = False,
        max_retries: int = 5,
        retry_base_delay: float = 10.0,
        timeout: float = 300,
    ):
        self.model = model
        self.concurrency = concurrency
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking

        http_client = httpx.AsyncClient(timeout=timeout, trust_env=False)
        self._client = AsyncOpenAI(
            base_url=_normalize_base_url(base_url),
            api_key=api_key,
            timeout=timeout,
            http_client=http_client,
            max_retries=0,
        )
        self._counter = _CallCounter()
        self._semaphore = asyncio.Semaphore(concurrency)

    def get_call_count(self) -> int:
        return self._counter._successes

    def get_call_stats(self) -> dict:
        return self._counter.snapshot()

    def get_usage_stats(self) -> dict:
        return self.get_call_stats()

    def reset_call_count(self):
        self._counter.reset()

    def _build_kwargs(self, messages: List[dict], temperature: Optional[float]) -> dict:
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature if temperature is not None else self.temperature,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": self.enable_thinking}},
        }
        if self.max_tokens:
            kwargs["max_tokens"] = self.max_tokens
        return kwargs

    async def chat(self, messages: List[dict], temperature: Optional[float] = None) -> str:
        """Run a single chat completion and return the assistant text."""

        @retry(**_make_retry_kwargs(5, 10.0))
        async def _call():
            self._counter.mark_attempt()
            try:
                resp = await self._client.chat.completions.create(**self._build_kwargs(messages, temperature))
                text = _extract_message_text(resp.choices[0].message)
            except Exception:
                self._counter.mark_failure()
                raise
            self._counter.mark_success(_usage_to_dict(getattr(resp, "usage", None)))
            return text

        return await _call()

    async def batch_chat(
        self, messages_list: List[List[dict]], temperature: Optional[float] = None
    ) -> List[str]:
        """Run many chat completions concurrently, bounded by the semaphore."""

        async def _limited_chat(messages: List[dict]) -> str:
            async with self._semaphore:
                return await self.chat(messages, temperature=temperature)

        return await asyncio.gather(*[_limited_chat(m) for m in messages_list])


class LLMClient:
    """Config-driven wrapper around :class:`AsyncLLMClient`.

    Accepts the ``llm`` section of ``config.yaml`` (either concrete values or
    ``*_env`` variable names) and exposes the same public interface as
    :class:`AsyncLLMClient` so the inference harness needs no changes.
    """

    def __init__(self, config: dict):
        if isinstance(config, AsyncLLMClient):
            self._client = config
            return

        base_url = config.get("base_url")
        api_key = config.get("api_key")
        if not base_url or not api_key:
            base_url = os.getenv(str(config.get("base_url_env", "")))
            api_key = os.getenv(str(config.get("api_key_env", "")))

        model = config.get("model") or (
            os.getenv(str(config["model_env"])) if config.get("model_env") else None
        )
        if not model:
            raise ValueError("Missing llm.model or llm.model_env in config")

        concurrency = config.get("concurrency")
        if concurrency is None and config.get("concurrency_env"):
            concurrency = os.getenv(str(config["concurrency_env"]))

        self._client = AsyncLLMClient(
            api_key=str(api_key),
            base_url=str(base_url),
            model=str(model),
            concurrency=int(concurrency) if concurrency is not None else 50,
            temperature=float(config.get("temperature", 0.0)),
            max_tokens=int(config.get("max_tokens", 8192)),
            enable_thinking=bool(config.get("enable_thinking", False)),
            max_retries=int(config.get("max_retries", 5)),
            retry_base_delay=float(config.get("retry_base_delay", 10.0)),
            timeout=float(config.get("timeout", 300)),
        )

    def get_call_count(self) -> int:
        return self._client.get_call_count()

    def get_call_stats(self) -> dict:
        return self._client.get_call_stats()

    def get_usage_stats(self) -> dict:
        return self._client.get_usage_stats()

    def reset_call_count(self):
        self._client.reset_call_count()

    async def chat(self, messages: List[dict], temperature: Optional[float] = None) -> str:
        return await self._client.chat(messages, temperature=temperature)

    async def batch_chat(
        self, messages_list: List[List[dict]], temperature: Optional[float] = None
    ) -> List[str]:
        return await self._client.batch_chat(messages_list, temperature=temperature)
