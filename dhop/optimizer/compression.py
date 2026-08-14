from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

_APPROX_CHARS_PER_TOKEN = 4
_DEFAULT_HARD_RESERVE_TOKENS = 4096
_DEFAULT_AUTO_COMPACT_BUFFER_TOKENS = 20000
_DEFAULT_RECENT_TAIL_TOKENS = 30000
_DEFAULT_FORCE_TAIL_TOKENS = 12000

_SUMMARY_PROMPT = """\
Please summarize the following conversation history from an NER prompt optimization session.
Preserve:
1. Key decisions and hypotheses about prompt improvements
2. Specific file paths, candidate names, and evaluation scores mentioned
3. Tool results that revealed important patterns (error types, entity mismatches)
4. The current state of the optimization (best score, current iteration)

Be concise but preserve all factual details (numbers, names, paths)."""


def _get_text_from_content(content: Any) -> str:
    """Extract plain text from message content (string or content blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        parts = []
        for key in ("text", "thinking", "data", "content", "input"):
            if key in content:
                parts.append(_get_text_from_content(content[key]))
        return "\n".join(part for part in parts if part)
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(_get_text_from_content(block))
            elif hasattr(block, "text"):
                parts.append(block.text)
            elif hasattr(block, "thinking"):
                parts.append(block.thinking)
            elif hasattr(block, "input"):
                parts.append(json.dumps(block.input, ensure_ascii=False, default=str))
        return "\n".join(parts)
    return str(content)


class ContextCompressor:
    def __init__(
        self,
        token_threshold: int = 80000,
        summary_max_tokens: int = 8192,
        keep_recent_turns: int = 4,
        system: str = "",
        context_window: int = 262144,
        max_tokens: int = 8192,
    ):
        self.token_threshold = token_threshold
        self.summary_max_tokens = summary_max_tokens
        self.keep_recent_turns = keep_recent_turns
        self.system = system
        self.context_window = context_window
        self.max_tokens = max_tokens
        self.compression_count = 0
        self.tokens_saved = 0
        self._encoding = self._load_encoding()
        self.static_overhead_tokens = 0
        self.last_api_context_tokens: int | None = None
        self.last_api_message_count: int | None = None
        self.usage_based_estimates = 0
        self.fallback_estimates = 0
        self.cost_ledger = None

    def _load_encoding(self):
        try:
            import tiktoken
            return tiktoken.get_encoding("cl100k_base")
        except Exception:
            logger.warning("tiktoken not available, falling back to character estimation")
            return None

    def estimate_tokens(self, messages: list[dict]) -> int:
        if self._encoding is None:
            return self._estimate_tokens_fallback(messages)
        total = 0
        for msg in messages:
            content = msg.get("content", "")
            text = _get_text_from_content(content)
            total += len(self._encoding.encode(text))
            total += 3
        return total

    def estimate_text_tokens(self, text: str) -> int:
        if not text:
            return 0
        if self._encoding is not None:
            return len(self._encoding.encode(text))
        return max(1, (len(text) + _APPROX_CHARS_PER_TOKEN - 1) // _APPROX_CHARS_PER_TOKEN)

    def _estimate_tokens_fallback(self, messages: list[dict]) -> int:
        text = json.dumps(messages, ensure_ascii=False, default=str)
        total_chars = len(text)
        import unicodedata
        cjk_chars = sum(1 for c in text if unicodedata.category(c) in ("Lo", "Nl") or "㐀" <= c <= "䶿" or "豈" <= c <= "﫿")
        ascii_chars = total_chars - cjk_chars
        return int(cjk_chars / 1.2 + ascii_chars / 3)

    def set_static_request_context(self, *, system: str = "", tools: list[dict] | None = None) -> None:
        """Record static request overhead not stored in message history."""
        tools_text = json.dumps(tools or [], ensure_ascii=False, default=str)
        self.static_overhead_tokens = self.estimate_text_tokens(system) + self.estimate_text_tokens(tools_text)

    def note_api_response(self, messages_after_response: list[dict], usage: Any) -> None:
        """Seed future estimates from API-reported context usage."""
        input_tokens = _usage_int(usage, "input_tokens")
        output_tokens = _usage_int(usage, "output_tokens")
        cache_read = _usage_int(usage, "cache_read_input_tokens")
        cache_create = _usage_int(usage, "cache_creation_input_tokens")
        total = input_tokens + output_tokens + cache_read + cache_create
        if total <= 0:
            self.last_api_context_tokens = None
            self.last_api_message_count = None
            return
        self.last_api_context_tokens = total
        self.last_api_message_count = len(messages_after_response)

    def reset_usage_anchor(self) -> None:
        self.last_api_context_tokens = None
        self.last_api_message_count = None

    @property
    def hard_input_limit(self) -> int:
        return max(1, self.context_window - self.max_tokens - _DEFAULT_HARD_RESERVE_TOKENS)

    @property
    def auto_compact_limit(self) -> int:
        buffered = max(1, self.hard_input_limit - _DEFAULT_AUTO_COMPACT_BUFFER_TOKENS)
        return min(self.token_threshold, buffered)

    def projected_tokens(self, messages: list[dict]) -> int:
        """Estimate the next request size using API usage when available."""
        if (
            self.last_api_context_tokens is not None
            and self.last_api_message_count is not None
            and 0 <= self.last_api_message_count <= len(messages)
        ):
            added = messages[self.last_api_message_count:]
            self.usage_based_estimates += 1
            return self.last_api_context_tokens + self.estimate_tokens(added)
        self.fallback_estimates += 1
        return self.static_overhead_tokens + self.estimate_tokens(messages)

    def _is_over_safe_limit(self, estimated: int) -> bool:
        return estimated >= self.auto_compact_limit

    async def maybe_compress(
        self,
        messages: list[dict],
        client: Any,
        model: str,
    ) -> bool:
        estimated = self.projected_tokens(messages)
        if estimated < self.auto_compact_limit:
            return False

        old_messages, recent_messages = self._split_history_for_compression(
            messages,
            recent_token_budget=_DEFAULT_RECENT_TAIL_TOKENS,
        )

        if not old_messages:
            self._trim_recent_messages_to_budget(messages, recent_token_budget=_DEFAULT_RECENT_TAIL_TOKENS)
            return False

        logger.info(
            "Compressing context: estimated=%d tokens, compressing %d messages, keeping %d",
            estimated, len(old_messages), len(recent_messages),
        )

        summary = await self._generate_summary(old_messages, client, model)
        self.compression_count += 1

        anchor = self._build_anchor(messages)

        summary_msgs = [
            {"role": "user", "content": f"<context_summary>\n{summary}\n</context_summary>"},
            {"role": "assistant", "content": "Understood. I will continue based on this compressed history."},
        ]
        messages[:] = [anchor] + summary_msgs + recent_messages
        self.reset_usage_anchor()

        new_estimated = self.projected_tokens(messages)
        self.tokens_saved += max(0, estimated - new_estimated)
        logger.info("Compression complete: %d -> %d estimated tokens", estimated, new_estimated)
        if new_estimated >= self.hard_input_limit:
            logger.warning(
                "Compression insufficient: still estimated %d tokens (hard input limit ~%d). "
                "May hit context limit on next API call.",
                new_estimated,
                self.hard_input_limit,
            )
        return True

    async def force_compress(
        self,
        messages: list[dict],
        client: Any,
        model: str,
    ) -> bool:
        """Aggressively compress regardless of token threshold."""
        estimated = self.projected_tokens(messages)
        old_messages, recent_messages = self._split_history_for_compression(
            messages,
            recent_token_budget=_DEFAULT_FORCE_TAIL_TOKENS,
            force=True,
        )

        if not old_messages:
            self._trim_recent_messages_to_budget(messages, recent_token_budget=_DEFAULT_FORCE_TAIL_TOKENS)
            return False

        logger.warning(
            "Force-compressing context: estimated=%d tokens, keeping only %d recent messages",
            estimated, len(recent_messages),
        )

        summary = await self._generate_summary(old_messages, client, model)
        self.compression_count += 1

        anchor = self._build_anchor(messages)

        summary_msgs = [
            {"role": "user", "content": f"<context_summary>\n{summary}\n</context_summary>"},
            {"role": "assistant", "content": "Understood. I will continue based on this compressed history."},
        ]
        messages[:] = [anchor] + summary_msgs + recent_messages
        self.reset_usage_anchor()

        new_estimated = self.projected_tokens(messages)
        self.tokens_saved += max(0, estimated - new_estimated)
        logger.warning("Force compression complete: %d -> %d estimated tokens", estimated, new_estimated)
        return True

    async def _generate_summary(self, old_messages: list[dict], client: Any, model: str) -> str:
        remaining = list(old_messages)
        last_exc: Exception | None = None
        for attempt in range(4):
            history_text = json.dumps(remaining, ensure_ascii=False, default=str)
            try:
                if self.cost_ledger is None:
                    response = await client.messages.create(
                        model=model, max_tokens=self.summary_max_tokens,
                        messages=[{"role": "user", "content": _SUMMARY_PROMPT + "\n\n" + history_text}],
                        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                    )
                else:
                    async with self.cost_ledger.request_slot():
                        response = await client.messages.create(
                            model=model, max_tokens=self.summary_max_tokens,
                            messages=[{"role": "user", "content": _SUMMARY_PROMPT + "\n\n" + history_text}],
                            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                        )
                        self.cost_ledger.record(getattr(response, "usage", None))
                break
            except Exception as exc:
                last_exc = exc
                if not _looks_like_overflow(exc) or len(remaining) <= 1 or attempt >= 3:
                    raise
                drop = max(1, len(remaining) // 4)
                logger.warning("Compression summary overflow; dropping %d oldest messages and retrying", drop)
                remaining = remaining[drop:]
        else:
            raise RuntimeError(f"Compression summary failed: {last_exc}")
        for block in response.content:
            if hasattr(block, "text"):
                return block.text
        raise RuntimeError(f"No text block in compression summary response: {[type(b).__name__ for b in response.content]}")

    def _build_anchor(self, messages: list[dict]) -> dict:
        if not messages:
            return {"role": "user", "content": "<current_task />"}
        first_content = messages[0].get("content", "")
        if first_content:
            return {"role": "user", "content": f"<current_task>\n{_get_text_from_content(first_content)}\n</current_task>"}
        return messages[0]

    def _split_history_for_compression(
        self,
        messages: list[dict],
        *,
        recent_token_budget: int,
        force: bool = False,
    ) -> tuple[list[dict], list[dict]]:
        if len(messages) <= 1:
            return [], []
        if force:
            start = max(1, len(messages) - 1)
            return messages[1:start], messages[start:]

        min_recent = max(1, self.keep_recent_turns * 2)
        start = len(messages)
        tokens = 0
        while start > 1:
            msg_tokens = self.estimate_tokens([messages[start - 1]])
            if start < len(messages) and tokens + msg_tokens > recent_token_budget:
                break
            tokens += msg_tokens
            start -= 1
            if len(messages) - start >= min_recent and tokens >= recent_token_budget:
                break
        start = max(1, start)
        return messages[1:start], messages[start:]

    def _trim_recent_messages_to_budget(self, messages: list[dict], *, recent_token_budget: int) -> None:
        if len(messages) <= 1:
            return
        anchor = self._build_anchor(messages)
        recent: list[dict] = []
        tokens = 0
        for msg in reversed(messages[1:]):
            msg_tokens = self.estimate_tokens([msg])
            if recent and tokens + msg_tokens > recent_token_budget:
                break
            recent.append(msg)
            tokens += msg_tokens
        recent.reverse()
        if len(recent) < len(messages) - 1:
            messages[:] = [anchor] + recent
            self.reset_usage_anchor()


def _usage_int(usage: Any, key: str) -> int:
    if usage is None:
        return 0
    if isinstance(usage, dict):
        value = usage.get(key, 0)
    else:
        value = getattr(usage, key, 0)
    if not isinstance(value, (int, float, str)):
        return 0
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _looks_like_overflow(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        phrase in msg
        for phrase in (
            "context length",
            "too long",
            "prompt-too-long",
            "maximum context",
            "input tokens",
            "contextwindow",
        )
    )
