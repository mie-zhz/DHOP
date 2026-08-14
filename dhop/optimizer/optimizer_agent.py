from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import anthropic
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential

from dhop.optimizer.compression import ContextCompressor, _usage_int
from dhop.optimizer.cost import OptimizerCostBudgetExhausted, OptimizerCostLedger
from dhop.optimizer.dispatcher import ToolDispatcher
from dhop.optimizer.protocol import AgentResult
from dhop.optimizer.tools.base import ToolRegistry

logger = logging.getLogger(__name__)


STATUS_OK = "ok"
STATUS_API_ERROR = "api_error"
STATUS_CONTEXT_OVERFLOW = "context_overflow"
STATUS_MAX_TOOL_ITERATIONS = "max_tool_iterations"
STATUS_NON_RETRYABLE = "non_retryable"
STATUS_OPTIMIZER_COST_EXHAUSTED = "optimizer_cost_exhausted"


def _api_error_status(exc: anthropic.APIError) -> int | None:
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    return status_code if isinstance(status_code, int) else None


def _is_non_retryable_api_error(exc: anthropic.APIError) -> bool:
    text = str(exc).lower()
    status_code = _api_error_status(exc)
    if "no available accounts" in text:
        return True
    if status_code in {400, 401, 403, 404, 422}:
        return True
    return False


def _looks_like_context_overflow(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(phrase in text for phrase in (
        "context length",
        "too long",
        "prompt-too-long",
        "maximum context length",
        "input tokens",
        "exceeds safe input budget",
    ))


def _is_retryable_api_error(exc: BaseException) -> bool:
    if not isinstance(exc, anthropic.APIError):
        return False
    if _looks_like_context_overflow(exc):
        return False
    return not _is_non_retryable_api_error(exc)


def _to_content_blocks(content) -> list[dict]:
    blocks: list[dict] = []
    for block in content:
        if block.type == "text":
            blocks.append({"type": "text", "text": block.text})
        elif block.type == "tool_use":
            blocks.append({"type": "tool_use", "id": block.id, "name": block.name, "input": block.input})
        elif block.type == "thinking":
            blocks.append({"type": "thinking", "thinking": block.thinking})
        else:
            # Forward unrecognized block types (e.g. redacted_thinking) to avoid
            # API rejection when the truncated message history is sent back.
            raw = {}
            for attr in ("type", "thinking", "data", "signature"):
                if hasattr(block, attr):
                    raw[attr] = getattr(block, attr)
            if raw:
                blocks.append(raw)
    return blocks


class OptimizerAgent:
    """核心 agent 循环：Anthropic API + tool_use dispatch。"""

    def __init__(
        self,
        *,
        client: anthropic.AsyncAnthropic,
        model: str,
        tools: ToolRegistry,
        dispatcher: ToolDispatcher,
        compressor: ContextCompressor,
        max_iterations: int = 50,
        working_dir: Path,
        transcript_dir: Path | None = None,
        system: str = "",
        max_tokens: int = 8192,
        enable_thinking: bool = False,
        thinking_budget: int = 8192,
        api_retry_limit: int = 3,
        cost_ledger: OptimizerCostLedger | None = None,
    ):
        self.client = client
        self.model = model
        self.tools = tools
        self.dispatcher = dispatcher
        self.compressor = compressor
        self.max_iterations = max_iterations
        self.working_dir = working_dir
        self.transcript_dir = transcript_dir
        self.system = system
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self.thinking_budget = thinking_budget
        self.api_retry_limit = api_retry_limit
        self.cost_ledger = cost_ledger or OptimizerCostLedger()
        self.compressor.cost_ledger = self.cost_ledger

        self.messages: list[dict] = []
        self.usage: dict[str, int] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "raw_input_tokens": 0,
            "total_tokens": 0,
        }
        self.outer_call_count = 0
        self.outer_api_attempts = 0
        self.outer_api_failures = 0
        self._call_counter = 0

    async def run(self, prompt: str, *, system: str | None = None, append_prompt: bool = True) -> AgentResult:
        if system:
            self.system = system
        if append_prompt:
            self.messages.append({"role": "user", "content": prompt})

        tool_calls_total = 0
        iterations_used = 0

        for iteration in range(self.max_iterations):
            iterations_used = iteration + 1
            logger.info("[OptimizerAgent] Iteration %d/%d starting", iteration + 1, self.max_iterations)
            tool_schemas = self.tools.get_all_schemas()
            self.compressor.max_tokens = self.max_tokens

            try:
                context_issue = await self._prepare_context_for_request(tool_schemas)
            except OptimizerCostBudgetExhausted as exc:
                return AgentResult(
                    final_text=self._extract_last_text(),
                    status_code=STATUS_OPTIMIZER_COST_EXHAUSTED,
                    status_message=str(exc), usage=self.get_usage_stats(),
                    tool_calls_made=tool_calls_total, iterations_used=iterations_used,
                )
            if context_issue:
                logger.error(context_issue)
                return AgentResult(
                    final_text=self._extract_last_text(),
                    status_code=STATUS_CONTEXT_OVERFLOW,
                    status_message=context_issue,
                    usage=dict(self.usage),
                    tool_calls_made=tool_calls_total,
                    iterations_used=iterations_used,
                )

            try:
                response = await self._create_message_with_retry(tool_schemas)
            except anthropic.APIError as exc:
                status = STATUS_NON_RETRYABLE if _is_non_retryable_api_error(exc) else STATUS_API_ERROR
                if _looks_like_context_overflow(exc):
                    status = STATUS_CONTEXT_OVERFLOW
                message = f"Anthropic API error after retries: {exc}"
                logger.error("API error in iteration %d: %s", iteration, exc)
                return AgentResult(
                    final_text=self._extract_last_text(),
                    status_code=status,
                    status_message=message,
                    usage=dict(self.usage),
                    tool_calls_made=tool_calls_total,
                    iterations_used=iterations_used,
                )
            except OptimizerCostBudgetExhausted as exc:
                return AgentResult(
                    final_text=self._extract_last_text(),
                    status_code=STATUS_OPTIMIZER_COST_EXHAUSTED,
                    status_message=str(exc), usage=self.get_usage_stats(),
                    tool_calls_made=tool_calls_total, iterations_used=iterations_used,
                )
            except Exception as exc:
                message = f"Outer API request failed: {exc}"
                logger.error("Unexpected API error in iteration %d: %s", iteration, exc)
                return AgentResult(
                    final_text=self._extract_last_text(),
                    status_code=STATUS_API_ERROR,
                    status_message=message,
                    usage=dict(self.usage),
                    tool_calls_made=tool_calls_total,
                    iterations_used=iterations_used,
                )

            input_delta = _usage_int(getattr(response, "usage", None), "input_tokens")
            output_delta = _usage_int(getattr(response, "usage", None), "output_tokens")
            cache_read_delta = _usage_int(getattr(response, "usage", None), "cache_read_input_tokens")
            cache_creation_delta = _usage_int(getattr(response, "usage", None), "cache_creation_input_tokens")
            raw_input_delta = input_delta + cache_read_delta + cache_creation_delta
            self.usage["input_tokens"] += input_delta
            self.usage["output_tokens"] += output_delta
            self.usage["cache_read_input_tokens"] += cache_read_delta
            self.usage["cache_creation_input_tokens"] += cache_creation_delta
            self.usage["raw_input_tokens"] += raw_input_delta
            self.usage["total_tokens"] += raw_input_delta + output_delta
            self._log_transcript(response)
            logger.info(
                "[OptimizerAgent] API call %d | input_tokens=%d output_tokens=%d stop_reason=%s",
                self._call_counter,
                input_delta,
                output_delta,
                response.stop_reason,
            )

            assistant_content = _to_content_blocks(response.content)
            self.messages.append({"role": "assistant", "content": assistant_content})
            self.compressor.note_api_response(self.messages, getattr(response, "usage", None))

            # Log thinking blocks for debug
            for block in assistant_content:
                if block.get("type") == "thinking":
                    snippet = block.get("thinking", "")[:200]
                    logger.info("[OptimizerAgent] thinking snippet: %s...", snippet.replace("\n", " "))

            if response.stop_reason == "end_turn":
                final_text = self._extract_text(assistant_content)
                logger.info("[OptimizerAgent] end_turn reached, returning after %d iterations", iterations_used)
                return AgentResult(
                    final_text=final_text,
                    status_code=STATUS_OK,
                    usage=dict(self.usage),
                    tool_calls_made=tool_calls_total,
                    iterations_used=iterations_used,
                )

            tool_use_blocks = [b for b in assistant_content if b.get("type") == "tool_use"]
            tool_calls_total += len(tool_use_blocks)

            for block in tool_use_blocks:
                logger.info(
                    "[OptimizerAgent] tool_use -> %s | input=%s",
                    block.get("name"),
                    json.dumps(block.get("input", {}), ensure_ascii=False, default=str)[:300],
                )

            tool_results = await self.dispatcher.dispatch_all(tool_use_blocks)

            for result in tool_results:
                if isinstance(result, dict) and result.get("type") == "tool_result":
                    content = result.get("content", "")
                    snippet = content[:200] if isinstance(content, str) else str(content)[:200]
                    logger.info(
                        "[OptimizerAgent] tool_result <- %s | %s...",
                        result.get("tool_use_id", "?")[:8],
                        snippet.replace("\n", " "),
                    )

            self.messages.append({"role": "user", "content": tool_results})

        return AgentResult(
            final_text=self._extract_last_text(),
            status_code=STATUS_MAX_TOOL_ITERATIONS,
            status_message="Agent reached max_tool_iterations before end_turn",
            usage=dict(self.usage),
            tool_calls_made=tool_calls_total,
            iterations_used=iterations_used,
        )

    def get_outer_call_count(self) -> int:
        return self.outer_call_count

    def get_usage_stats(self) -> dict[str, int]:
        return {
            "attempts": self.outer_api_attempts,
            "successes": self.cost_ledger.successes,
            "failures": self.outer_api_failures,
            **self.cost_ledger.snapshot(),
        }

    async def _prepare_context_for_request(self, tool_schemas: list[dict]) -> str | None:
        self.compressor.set_static_request_context(system=self.system, tools=tool_schemas)
        try:
            await self.compressor.maybe_compress(self.messages, self.client, self.model)
        except OptimizerCostBudgetExhausted:
            raise
        except Exception as exc:
            return f"Context compression failed: {exc}"

        if self.compressor.projected_tokens(self.messages) >= self.compressor.hard_input_limit:
            try:
                await self.compressor.force_compress(self.messages, self.client, self.model)
            except OptimizerCostBudgetExhausted:
                raise
            except Exception as exc:
                return f"Hard-limit context compression failed: {exc}"

        projected_tokens = self.compressor.projected_tokens(self.messages)
        if projected_tokens >= self.compressor.hard_input_limit:
            return (
                f"Context exceeds safe input budget after compression: "
                f"estimated_input_tokens={projected_tokens}, "
                f"hard_input_limit={self.compressor.hard_input_limit}"
            )
        return None

    async def _create_message_with_retry(self, tool_schemas: list[dict]) -> Any:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(self.api_retry_limit + 1),
            wait=wait_exponential(multiplier=1, min=1, max=30),
            retry=retry_if_exception(_is_retryable_api_error),
            reraise=True,
        ):
            with attempt:
                self.outer_api_attempts += 1
                try:
                    async with self.cost_ledger.request_slot():
                        response = await self.client.messages.create(
                            model=self.model,
                            max_tokens=self.max_tokens,
                            system=self.system,
                            tools=tool_schemas,
                            messages=self.messages,
                            thinking={"type": "enabled", "budget_tokens": self.thinking_budget} if self.enable_thinking else anthropic.NOT_GIVEN,
                            extra_body={"chat_template_kwargs": {"enable_thinking": self.enable_thinking}},
                        )
                        self.cost_ledger.record(getattr(response, "usage", None))
                except anthropic.APIError:
                    self.outer_api_failures += 1
                    raise
                self.outer_call_count += 1
                return response
        raise RuntimeError("unreachable: AsyncRetrying exhausted without raising")

    def _extract_text(self, content: list[dict]) -> str:
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(parts).strip()

    def _extract_last_text(self) -> str:
        for msg in reversed(self.messages):
            if msg.get("role") == "assistant":
                return self._extract_text(msg.get("content", []))
        return ""

    def _log_transcript(self, response) -> None:
        if not self.transcript_dir:
            return
        self.transcript_dir.mkdir(parents=True, exist_ok=True)
        self._call_counter += 1
        input_delta = _usage_int(getattr(response, "usage", None), "input_tokens")
        output_delta = _usage_int(getattr(response, "usage", None), "output_tokens")
        cache_read_delta = _usage_int(getattr(response, "usage", None), "cache_read_input_tokens")
        cache_creation_delta = _usage_int(getattr(response, "usage", None), "cache_creation_input_tokens")
        raw_input_delta = input_delta + cache_read_delta + cache_creation_delta
        entry = {
            "call_number": self._call_counter,
            "model": self.model,
            "usage": {
                "input_tokens_delta": input_delta,
                "output_tokens_delta": output_delta,
                "cache_read_input_tokens_delta": cache_read_delta,
                "cache_creation_input_tokens_delta": cache_creation_delta,
                "raw_input_tokens_delta": raw_input_delta,
                "input_tokens_total": raw_input_delta,
                "output_tokens_total": output_delta,
                "total_tokens": raw_input_delta + output_delta,
                "input_tokens_cumulative": self.usage.get("input_tokens", 0),
                "output_tokens_cumulative": self.usage.get("output_tokens", 0),
                "cache_read_input_tokens_cumulative": self.usage.get("cache_read_input_tokens", 0),
                "cache_creation_input_tokens_cumulative": self.usage.get("cache_creation_input_tokens", 0),
                "raw_input_tokens_cumulative": self.usage.get("raw_input_tokens", 0),
                "total_tokens_cumulative": self.usage.get("total_tokens", 0),
            },
            "stop_reason": response.stop_reason,
            "content": _to_content_blocks(response.content),
        }
        path = self.transcript_dir / f"call_{self._call_counter:03d}.json"
        path.write_text(
            json.dumps(entry, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
