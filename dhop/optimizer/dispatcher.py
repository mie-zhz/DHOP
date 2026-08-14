from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path

from dhop.optimizer.tools.base import ToolContext

logger = logging.getLogger(__name__)

_CHARS_PER_TOKEN = 4
_TRUNCATION_MARKER = "[tool output truncated]"


class ToolDispatcher:
    def __init__(
        self,
        registry,
        ctx: ToolContext,
        *,
        read_parallelism: int = 8,
        max_result_tokens: int = 12000,
        max_wave_tokens: int = 30000,
        spill_dir: Path | None = None,
    ):
        self.registry = registry
        self.ctx = ctx
        self.read_parallelism = read_parallelism
        self.max_result_tokens = max_result_tokens
        self.max_wave_tokens = max_wave_tokens
        self.spill_dir = spill_dir or (ctx.working_dir / "temp" / "tool_results")
        self.call_count = 0

    async def dispatch_all(self, tool_use_blocks: list[dict]) -> list[dict]:
        results: list[dict] = []
        readonly_names = self.registry.all_readonly_names()

        for wave in self._partition_waves(tool_use_blocks, readonly_names):
            if not wave:
                continue
            is_read_wave = all(str(b["name"]) in readonly_names for b in wave)
            if is_read_wave and len(wave) > 1:
                sem = asyncio.Semaphore(self.read_parallelism)

                async def _run(block: dict, _sem: asyncio.Semaphore = sem) -> tuple[str, bool]:
                    async with _sem:
                        return await self._dispatch_one(block)

                outputs = await asyncio.gather(*[_run(b) for b in wave])
            else:
                outputs = [await self._dispatch_one(b) for b in wave]

            contents = self._budget_wave_outputs(wave, [output for output, _ in outputs])
            for block, content, (_, is_error) in zip(wave, contents, outputs):
                result = {
                    "type": "tool_result",
                    "tool_use_id": block["id"],
                    "content": content,
                }
                if is_error:
                    result["is_error"] = True
                results.append(result)
        return results

    async def _dispatch_one(self, block: dict) -> tuple[str, bool]:
        self.call_count += 1
        name = str(block["name"])
        input_data = block.get("input", {})
        logger.debug("Dispatching tool: %s", name)
        try:
            return await self.registry.dispatch(name, input_data, self.ctx), False
        except KeyError:
            logger.warning("Unknown tool requested by agent: %s", name)
            return self._unknown_tool_message(name), True

    def _unknown_tool_message(self, name: str) -> str:
        available_names = sorted(schema["name"] for schema in self.registry.get_all_schemas())
        return (
            f"Error: Unknown tool `{name}`. This tool is not available in the current harness.\n"
            f"Available tools: {', '.join(available_names)}."
            "\n"
            "Revise your next action using only the available tools, or finish with the "
            "required proposal files if no tool is needed."
        )

    def _budget_wave_outputs(self, wave: list[dict], outputs: list[str]) -> list[str]:
        budgeted: list[str] = []
        remaining = max(1, self.max_wave_tokens)
        for block, output in zip(wave, outputs):
            allowed = min(self.max_result_tokens, remaining)
            if _approx_tokens(output) > allowed:
                output = self._truncate_and_spill(str(block["id"]), output, allowed)
            budgeted.append(output)
            remaining = max(0, remaining - _approx_tokens(output))
        return budgeted

    def _truncate_and_spill(self, tool_use_id: str, output: str, token_budget: int) -> str:
        self.spill_dir.mkdir(parents=True, exist_ok=True)
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", tool_use_id)[:80] or "tool_result"
        full_path = self.spill_dir / f"{safe_id}.txt"
        full_path.write_text(output, encoding="utf-8")

        char_budget = max(200, token_budget * _CHARS_PER_TOKEN)
        metadata = (
            f"{_TRUNCATION_MARKER}\n"
            f"original_chars: {len(output)}\n"
            f"approximate_tokens: {_approx_tokens(output)}\n"
            f"full_output_path: {full_path.relative_to(self.ctx.working_dir)}\n"
            f"showing_head_and_tail:\n"
        )
        body_budget = max(100, char_budget - len(metadata) - 32)
        head_chars = max(50, body_budget // 2)
        tail_chars = max(50, body_budget - head_chars)
        return f"{metadata}{output[:head_chars]}\n...\n{output[-tail_chars:]}"

    @staticmethod
    def _partition_waves(blocks: list[dict], readonly_names: set[str]) -> list[list[dict]]:
        waves: list[list[dict]] = []
        current: list[dict] = []
        current_is_read: bool | None = None

        for block in blocks:
            is_read = str(block["name"]) in readonly_names
            if is_read:
                if current_is_read in (None, True):
                    current.append(block)
                    current_is_read = True
                    continue
                waves.append(current)
                current = [block]
                current_is_read = True
                continue
            if current:
                waves.append(current)
            waves.append([block])
            current = []
            current_is_read = None
        if current:
            waves.append(current)
        return waves


def _approx_tokens(text: str) -> int:
    return max(1, (len(text) + _CHARS_PER_TOKEN - 1) // _CHARS_PER_TOKEN)
