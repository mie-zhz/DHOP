from __future__ import annotations

from pathlib import Path

from dhop.optimizer.optimizer_agent import OptimizerAgent
from dhop.optimizer.protocol import AgentResult, RunnerResult


class OptimizerAgentAdapter:
    """适配 OptimizerAgent 到 OuterRunner 的 run/continue_run 接口。"""

    def __init__(self, agent_loop: OptimizerAgent, proposals_dir: Path):
        self.agent_loop = agent_loop
        self.proposals_dir = proposals_dir
        self._continuation_count = 0

    async def run(self, prompt: str, *, session_dir: Path) -> RunnerResult:
        self._continuation_count = 0
        result = await self.agent_loop.run(prompt)
        return self._to_runner_result(result, session_dir)

    async def continue_run(
        self,
        continuation_prompt: str,
        *,
        session_dir: Path,
        prior_result: RunnerResult | None = None,
    ) -> RunnerResult:
        self._continuation_count += 1
        result = await self.agent_loop.run(continuation_prompt)
        return self._to_runner_result(result, session_dir)

    def _to_runner_result(self, agent_result: AgentResult, session_dir: Path) -> RunnerResult:
        return RunnerResult(
            final_text=agent_result.final_text,
            status_code=agent_result.status_code,
            status_message=agent_result.status_message,
            proposals_found=self._scan_proposals(),
            transcript_paths=self._get_transcript_paths(session_dir),
            usage=agent_result.usage,
            continuation_count=self._continuation_count,
            tool_calls_made=agent_result.tool_calls_made,
        )

    def _scan_proposals(self) -> list[str]:
        if not self.proposals_dir.exists():
            return []
        return [
            p.stem
            for p in sorted(self.proposals_dir.iterdir(), key=lambda x: x.name)
            if p.is_file() and p.suffix in {".txt", ".md"} and p.name != "candidate_lineage.json"
        ]

    def _get_transcript_paths(self, session_dir: Path) -> list[Path]:
        llm_io = session_dir / "llm_io"
        if not llm_io.exists():
            return []
        return sorted(llm_io.glob("call_*.json"))
