from __future__ import annotations

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATHS = [
    ROOT / "config.yaml",
]

FORBIDDEN_OUTER_KEYS = {
    "compact_threshold_tokens",
    "compact_keep_recent",
    "subagent_max_turns",
    "protocol",
    "bootstrap_timeout",
    "compact_model",
    "compact_model_env",
    "model_context_window",
    "soft_compact_ratio",
    "hard_compact_ratio",
    "provider_env",
    "allow_shell",
    "allow_network",
    "claude_settings_path",
    "claude_settings_path_env",
}


def test_public_outer_harness_configs_use_anthropic_keys():
    for path in CONFIG_PATHS:
        if not path.exists():
            continue
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        outer = payload["outer_harness"]
        assert "task_prompt" in outer, f"{path} missing task_prompt"
        assert "provider" in outer, f"{path} missing provider"
        assert outer["provider"] == "anthropic", f"{path} provider must be anthropic"
        assert "model_env" in outer, f"{path} missing model_env"
        assert "base_url_env" in outer, f"{path} missing base_url_env"
        assert "api_key_env" in outer, f"{path} missing api_key_env"
        assert "claude_settings_path" not in outer, f"{path} still has claude_settings_path"
        assert not (FORBIDDEN_OUTER_KEYS & set(outer)), f"{path} still exposes legacy keys: {FORBIDDEN_OUTER_KEYS & set(outer)}"


def test_proposer_prompts_expose_current_contract():
    task_prompt = (ROOT / "prompts" / "meta_prompt.md").read_text(encoding="utf-8")
    learn_prompt = (ROOT / "prompts" / "meta_prompt_2.md").read_text(encoding="utf-8")

    assert "proposals/*.txt" in task_prompt or "proposals" in task_prompt
    assert "candidate_lineage.json" in task_prompt
    assert "research_log.jsonl" in learn_prompt


def test_all_harness_modules_importable():
    from dhop.optimizer.protocol import AgentResult, RunnerResult
    from dhop.optimizer.optimizer_agent import OptimizerAgent
    from dhop.optimizer.agent_adapter import OptimizerAgentAdapter
    from dhop.optimizer.dispatcher import ToolDispatcher
    from dhop.optimizer.compression import ContextCompressor
    from dhop.optimizer.subagent import SubAgent
    from dhop.optimizer.tools import create_tool_registry
    from dhop.optimizer.runner import OuterOptimizer
