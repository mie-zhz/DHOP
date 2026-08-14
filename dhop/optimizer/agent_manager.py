from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from dhop.optimizer.optimizer_agent import OptimizerAgent
from dhop.optimizer.protocol import AgentResult
from dhop.optimizer.subagent import SubAgent

logger = logging.getLogger(__name__)


class AgentManager:
    """管理后台探索子代理的生命周期：spawn、list、wait、collect。"""

    def __init__(self, working_dir: Path, parent_agent_loop: OptimizerAgent):
        self.working_dir = working_dir
        self.parent = parent_agent_loop
        self.agents_dir = working_dir / "agents"
        self.agents_dir.mkdir(parents=True, exist_ok=True)

        self._agents: dict[str, SubAgent] = {}
        self._tasks: dict[str, asyncio.Task] = {}
        self._status: dict[str, str] = {}
        self._results: dict[str, AgentResult | None] = {}

    def spawn(
        self,
        name: str,
        directive: str,
        owned_paths: list[str] | None = None,
    ) -> str:
        """派生一个后台子代理并立即返回。"""
        if name in self._agents:
            # 如果已存在同名 agent 且已完成，允许覆盖；否则报错
            if self._status.get(name) in ("running", "pending"):
                raise ValueError(f"Agent '{name}' is already running")

        agent = SubAgent(
            parent=self.parent,
            name=name,
            directive=directive,
            agents_dir=self.agents_dir,
            owned_paths=owned_paths or [],
        )
        self._agents[name] = agent
        self._status[name] = "pending"
        self._results[name] = None

        task = asyncio.create_task(self._run_agent(name, agent))
        self._tasks[name] = task
        logger.info("Spawned agent '%s' with directive: %s...", name, directive[:80])
        return name

    async def _run_agent(self, name: str, agent: SubAgent) -> None:
        self._status[name] = "running"
        try:
            result = await agent.run()
            self._results[name] = result
            self._status[name] = "completed"
            logger.info("Agent '%s' completed", name)
        except Exception as exc:
            self._status[name] = "failed"
            logger.exception("Agent '%s' failed: %s", name, exc)
            # 写入失败信息到结果文件
            agent.write_failure(str(exc))

    def list_agents(self) -> list[dict]:
        """返回所有子代理的状态摘要。"""
        return [
            {
                "name": name,
                "status": self._status.get(name, "unknown"),
                "has_result": self._results.get(name) is not None,
            }
            for name in sorted(self._agents.keys())
        ]

    async def wait(self, name: str, timeout: int = 300) -> str:
        """等待指定子代理完成，返回状态。"""
        if name not in self._tasks:
            return f"Agent '{name}' not found"
        task = self._tasks[name]
        if task.done():
            return self._status.get(name, "unknown")
        try:
            await asyncio.wait_for(task, timeout=timeout)
        except asyncio.TimeoutError:
            return f"Timeout waiting for agent '{name}'"
        return self._status.get(name, "unknown")

    def collect(self, name: str) -> str:
        """收集已完成子代理的结果。"""
        if name not in self._agents:
            return f"Agent '{name}' not found"
        agent = self._agents[name]
        result_text = agent.get_result_text()
        if result_text is None:
            status = self._status.get(name, "unknown")
            return f"Agent '{name}' has no result yet (status: {status})"
        return result_text

    def get_status(self, name: str) -> str:
        return self._status.get(name, "unknown")
