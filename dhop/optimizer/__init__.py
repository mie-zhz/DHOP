"""The outer optimization harness."""

from dhop.optimizer.runner import OuterOptimizer
from dhop.optimizer.optimizer_agent import OptimizerAgent
from dhop.optimizer.agent_adapter import OptimizerAgentAdapter
from dhop.optimizer.protocol import AgentResult, RunnerResult
from dhop.optimizer.engine.validation import ProposalValidationError, validate_proposals

__all__ = [
    "OuterOptimizer",
    "OptimizerAgent",
    "OptimizerAgentAdapter",
    "AgentResult",
    "RunnerResult",
    "ProposalValidationError",
    "validate_proposals",
]
