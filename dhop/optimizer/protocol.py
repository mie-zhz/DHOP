from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class AgentResult:
    """OptimizerAgent.run() 的返回结果。"""

    final_text: str
    status_code: str = "ok"
    status_message: str | None = None
    usage: dict = field(default_factory=dict)
    tool_calls_made: int = 0
    iterations_used: int = 0


@dataclass
class RunnerResult:
    """给 OuterRunner 的适配结果，保留重试逻辑所需字段。"""

    final_text: str
    status_code: str = "ok"
    status_message: str | None = None
    proposals_found: list[str] = field(default_factory=list)
    transcript_paths: list[Path] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    continuation_count: int = 0
    tool_calls_made: int = 0
