from __future__ import annotations

import copy
import json
import logging
from pathlib import Path

from dhop.optimizer.optimizer_agent import OptimizerAgent
from dhop.optimizer.compression import ContextCompressor
from dhop.optimizer.dispatcher import ToolDispatcher
from dhop.optimizer.protocol import AgentResult
from dhop.optimizer.tools.base import ToolContext

logger = logging.getLogger(__name__)

_FORK_BOILERPLATE = """\
你是一个探索子代理。你不是主代理，而是一个专注于特定探索任务的 worker。

规则（不可违反）：
1. 不要派生子代理，直接执行。
2. 不要对话、不要提问、不要建议下一步。
3. 直接使用工具（read_file, grep, glob, bash 等）收集信息。
4. 探索完成后，写一个简洁的结构化报告（不超过 500 字）。
5. 你的响应必须以 "Scope:" 开头。不要添加任何前言或思考过程。
6. 保持报告事实性、简洁，只包含与任务直接相关的内容。

输出格式（纯文本标签，非 markdown 标题）：
  Scope: <用一句话回显你的任务范围>
  Result: <答案或关键发现，严格限于上述范围>
  Key files: <相关文件路径 — 研究任务需包含>
  Issues: <仅当有需要标记的问题时列出>

现在开始执行你的任务。"""


def _build_child_messages(parent_messages: list[dict], directive: str) -> list[dict]:
    """构建子代理的初始消息列表。

    继承父代理的完整对话历史，追加一个包含 boilerplate + directive 的 user message。
    """
    messages = copy.deepcopy(parent_messages)
    content = f"{_FORK_BOILERPLATE}\n\n任务指令：\n{directive}"
    messages.append({"role": "user", "content": content})
    return messages


class SubAgent:
    """后台探索子代理：fork 父代理上下文，独立执行，结果落盘。"""

    def __init__(
        self,
        parent: OptimizerAgent,
        name: str,
        directive: str,
        agents_dir: Path,
        owned_paths: list[str] | None = None,
    ):
        self.parent = parent
        self.name = name
        self.directive = directive
        self.agent_dir = agents_dir / name
        self.agent_dir.mkdir(parents=True, exist_ok=True)
        self.owned_paths = owned_paths or []
        self._result_file = self.agent_dir / "result.md"
        self._transcript_dir = self.agent_dir / "llm_io"

    async def run(self) -> AgentResult:
        """Fork 并运行子代理，结果写入磁盘。"""
        child = self._fork_child()
        result = await child.run("", append_prompt=False)  # 消息已在 _fork_child 中注入
        self._persist_result(result)
        return result

    def _fork_child(self) -> OptimizerAgent:
        """创建子 OptimizerAgent，继承父代理上下文。"""
        child_messages = _build_child_messages(self.parent.messages, self.directive)

        # 子代理不应继承父 agent_state 中的任何对象引用（如 anthropic client 内含 RLock，
        # 无法被 deepcopy），防止级联 spawn 的同时避免序列化错误。
        child_agent_state: dict = {}
        if self.owned_paths:
            child_agent_state["_subagent_owned_paths"] = self.owned_paths
        child_ctx = ToolContext(
            working_dir=self.parent.working_dir,
            agent_state=child_agent_state,
        )

        child_dispatcher = ToolDispatcher(
            self.parent.tools,
            child_ctx,
            read_parallelism=getattr(self.parent.dispatcher, "read_parallelism", 8),
            max_result_tokens=getattr(self.parent.dispatcher, "max_result_tokens", 12000),
            max_wave_tokens=getattr(self.parent.dispatcher, "max_wave_tokens", 30000),
            spill_dir=getattr(self.parent.dispatcher, "spill_dir", None),
        )
        child_compressor = ContextCompressor(
            token_threshold=self.parent.compressor.token_threshold,
            summary_max_tokens=self.parent.compressor.summary_max_tokens,
            keep_recent_turns=self.parent.compressor.keep_recent_turns,
            system=self.parent.system,
            context_window=self.parent.compressor.context_window,
            max_tokens=self.parent.max_tokens,
        )

        child = OptimizerAgent(
            client=self.parent.client,
            model=self.parent.model,
            tools=self.parent.tools,
            dispatcher=child_dispatcher,
            compressor=child_compressor,
            max_iterations=self.parent.max_iterations,
            working_dir=self.parent.working_dir,
            transcript_dir=self._transcript_dir,
            system=self.parent.system,
            max_tokens=self.parent.max_tokens,
            api_retry_limit=self.parent.api_retry_limit,
            cost_ledger=self.parent.cost_ledger,
        )
        child.messages = child_messages
        return child

    def _persist_result(self, result: AgentResult) -> None:
        """将子代理结果持久化到磁盘。"""
        lines = [
            f"# Agent: {self.name}\n",
            "## Status\n",
            f"- status_code: {result.status_code}\n",
            f"- status_message: {result.status_message or 'N/A'}\n",
            f"- tool_calls_made: {result.tool_calls_made}\n",
            f"- iterations_used: {result.iterations_used}\n",
            "\n## Usage\n",
            f"```json\n{json.dumps(result.usage, ensure_ascii=False, indent=2)}\n```\n",
            "\n## Output\n",
            result.final_text or "(no output)",
        ]
        self._result_file.write_text("".join(lines), encoding="utf-8")

    def write_failure(self, error: str) -> None:
        """写入失败信息。"""
        content = f"# Agent: {self.name}\n\n## Status\n- status: failed\n- error: {error}\n"
        self._result_file.write_text(content, encoding="utf-8")

    def get_result_text(self) -> str | None:
        """读取持久化的结果文本。"""
        if not self._result_file.exists():
            return None
        text = self._result_file.read_text(encoding="utf-8")
        # 提取 Output 部分
        marker = "\n## Output\n"
        idx = text.find(marker)
        if idx != -1:
            return text[idx + len(marker):]
        return text
