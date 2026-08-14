"""The outer optimization harness.

An LLM-based optimization agent that accesses the shared evidence store
exclusively through filesystem tools. It drives the Propose–Evaluate–Learn
loop: each round it retrieves diagnostic evidence, proposes a batch of
candidate prompts (each carrying lineage metadata), the inner harness
evaluates them in parallel, and then the agent revisits the results to judge
whether each edit hypothesis is supported, appending conclusions to the
research log. Between rounds the agent's message history is summarized to
keep the context within the model window.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
from pathlib import Path
from string import Template

import anthropic

from dhop.optimizer.agent_adapter import OptimizerAgentAdapter
from dhop.optimizer.optimizer_agent import (
    STATUS_API_ERROR,
    STATUS_CONTEXT_OVERFLOW,
    STATUS_NON_RETRYABLE,
    STATUS_OK,
    STATUS_OPTIMIZER_COST_EXHAUSTED,
    OptimizerAgent,
)
from dhop.optimizer.agent_manager import AgentManager
from dhop.optimizer.compression import ContextCompressor
from dhop.optimizer.cost import OptimizerCostLedger, Pricing
from dhop.optimizer.dispatcher import ToolDispatcher
from dhop.optimizer.engine.validation import ProposalValidationError, validate_proposals
from dhop.evidence_store.store import EvidenceStore
from dhop.inference.harness import InnerInferenceHarness
from dhop.optimizer.protocol import RunnerResult
from dhop.optimizer.tools import create_tool_registry
from dhop.optimizer.tools.base import ToolContext

logger = logging.getLogger(__name__)

# Project root, resolved from this file so prompt paths work from any cwd.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def resolve_budget(config: dict) -> dict:
    """Resolve the effective budget settings from config.

    Returns a dict with ``budget_mode``, ``max_inference_calls``,
    ``max_optimizer_cost_usd`` and ``pricing``. Legacy keys under
    ``outer_harness`` are honoured as fallbacks.
    """
    outer_cfg = config.get("outer_harness", {})
    budget_cfg = config.get("budget", {})
    budget_mode = config.get("experiment", {}).get("budget_mode", "inference_calls")
    if budget_mode not in ("inference_calls", "optimizer_cost"):
        raise ValueError(f"invalid budget_mode: {budget_mode!r}")
    max_inference_calls = budget_cfg.get(
        "max_inference_calls", outer_cfg.get("max_inference_calls")
    )
    max_cost = budget_cfg.get("max_optimizer_cost_usd", outer_cfg.get("max_optimizer_cost_cny"))
    return {
        "budget_mode": budget_mode,
        "max_inference_calls": int(max_inference_calls) if max_inference_calls is not None else None,
        "max_optimizer_cost_usd": float(max_cost) if max_cost is not None else None,
        "pricing": Pricing.from_config(budget_cfg.get("pricing")),
    }


class OuterOptimizer:
    """Drive the Propose / Evaluate / Learn optimization loop."""

    def __init__(self, config: dict, inner_harness: InnerInferenceHarness):
        self.config = config
        self.inner = inner_harness
        self.storage: EvidenceStore = inner_harness.get_storage()

        outer_cfg = config.get("outer_harness", {})
        # Budget mode: "inference_calls" caps task-inference calls (the paper's
        # controlled budget); "optimizer_cost" caps optimizer USD cost instead,
        # with the inference cap raised to a generous safety value.
        budget = resolve_budget(config)
        self.budget_mode = budget["budget_mode"]
        self.max_inference_calls = budget["max_inference_calls"]
        self.max_optimizer_cost_usd = budget["max_optimizer_cost_usd"]
        self.pricing = budget["pricing"]
        self.max_outer_calls = outer_cfg.get("max_outer_calls")
        if self.max_outer_calls is not None:
            self.max_outer_calls = int(self.max_outer_calls)
        # Safety cap on the number of iterations; None means unbounded.
        self.max_iterations = outer_cfg.get("max_iterations")
        if self.max_iterations is not None:
            self.max_iterations = int(self.max_iterations)
        self.max_candidates_per_iteration = int(
            outer_cfg.get("max_candidates_per_iteration", 5)
        )

        _task_prompt = outer_cfg.get("task_prompt", "prompts/meta_prompt.md")
        self.task_prompt_file: Path = (
            Path(_task_prompt) if Path(_task_prompt).is_absolute() else _PROJECT_ROOT / _task_prompt
        )
        _learn_prompt = outer_cfg.get("learn_prompt")
        if _learn_prompt:
            self.learn_prompt_file: Path = (
                Path(_learn_prompt) if Path(_learn_prompt).is_absolute() else _PROJECT_ROOT / _learn_prompt
            )
        else:
            self.learn_prompt_file: Path = self.task_prompt_file.with_name("meta_prompt_2.md")

        self.max_completion_retry: int = int(outer_cfg.get("completion_retry_limit", 1))
        self.api_retry_limit: int = int(outer_cfg.get("api_retry_limit", 3))

        self.proposals_dir: Path = self.storage.runtime_dir / "proposals"
        self.temp_dir: Path = self.storage.runtime_dir / "temp"

        api_key = os.getenv(str(outer_cfg.get("api_key_env", "DHOP_OPTIMIZER_API_KEY")), "")
        base_url = os.getenv(str(outer_cfg.get("base_url_env", "DHOP_OPTIMIZER_API_BASE")), "")
        model = os.getenv(str(outer_cfg.get("model_env", "DHOP_OPTIMIZER_MODEL")), "claude-sonnet-4-20250514")
        self.model = model
        self.api_client = anthropic.AsyncAnthropic(api_key=api_key, base_url=base_url or None)

        self.agent: OptimizerAgentAdapter | None = None
        self._agent_loop: OptimizerAgent | None = None
        self._proposer_failure_events: list[dict] = []
        self._successful_iterations = 0
        self._optimization_status = "completed"
        self._optimization_stop_code: str | None = None
        self._optimization_stop_reason: str | None = None

    def _create_agent(self) -> OptimizerAgentAdapter:
        registry = create_tool_registry()
        ctx = ToolContext(working_dir=self.storage.runtime_dir)
        outer_cfg = self.config.get("outer_harness", {})
        dispatcher = ToolDispatcher(
            registry,
            ctx,
            max_result_tokens=int(outer_cfg.get("tool_result_max_tokens", 12000)),
            max_wave_tokens=int(outer_cfg.get("tool_result_wave_max_tokens", 30000)),
            spill_dir=self.temp_dir / "tool_results",
        )

        _system_prompt = outer_cfg.get("system_prompt")
        if _system_prompt:
            system_prompt_path = (
                Path(_system_prompt) if Path(_system_prompt).is_absolute() else _PROJECT_ROOT / _system_prompt
            )
        else:
            system_prompt_path = _PROJECT_ROOT / "prompts" / "system.md"
        system_prompt = ""
        if system_prompt_path.exists():
            system_prompt = system_prompt_path.read_text(encoding="utf-8")
            system_prompt = system_prompt.replace("${runtime_dir}", str(self.storage.runtime_dir))
            system_prompt = system_prompt.replace(
                "${skills_listing}",
                self._build_skills_listing(_PROJECT_ROOT / "prompts" / "skills"),
            )

        outer_max_tokens_str = os.environ.get("OUTER_HARNESS_MAX_TOKENS") or os.environ.get("OPTIMIZATION_MAX_TOKENS", "262144")
        context_window = int(outer_max_tokens_str)
        max_tokens = int(outer_cfg.get("max_tokens", 8192))
        enable_thinking = bool(outer_cfg.get("enable_thinking", False))
        thinking_budget = int(outer_cfg.get("thinking_budget_tokens", min(8192, max_tokens - 1024)))
        token_threshold = int((context_window - max_tokens) * 0.8)
        summary_max_tokens = int(outer_cfg.get("summary_max_tokens", 4096))

        compressor = ContextCompressor(
            token_threshold=token_threshold,
            summary_max_tokens=summary_max_tokens,
            system=system_prompt,
            context_window=context_window,
            max_tokens=max_tokens,
        )

        agent_loop = OptimizerAgent(
            client=self.api_client,
            model=self.model,
            tools=registry,
            dispatcher=dispatcher,
            compressor=compressor,
            max_iterations=int(self.config.get("outer_harness", {}).get("max_tool_iterations", 50)),
            working_dir=self.storage.runtime_dir,
            transcript_dir=self._make_transcript_dir(),
            system=system_prompt,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
            thinking_budget=thinking_budget,
            api_retry_limit=self.api_retry_limit,
            cost_ledger=OptimizerCostLedger(
                self.max_optimizer_cost_usd if self.budget_mode == "optimizer_cost" else None,
                pricing=self.pricing,
            ),
        )
        self._agent_loop = agent_loop

        agent_manager = AgentManager(self.storage.runtime_dir, agent_loop)
        ctx.agent_state["_agent_manager"] = agent_manager
        ctx.agent_state["_inner_harness"] = self.inner

        return OptimizerAgentAdapter(agent_loop, self.proposals_dir)

    def _make_transcript_dir(self) -> Path:
        return self.storage.get_optimizer_logs_dir() / "optimizer" / "llm_io"

    @staticmethod
    def _build_skills_listing(skills_dir: Path) -> str:
        if not skills_dir.is_dir():
            return "(no skills available)"
        import re
        frontmatter_re = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
        lines: list[str] = []
        for path in sorted(skills_dir.glob("*.md")):
            raw = path.read_text(encoding="utf-8")
            match = frontmatter_re.match(raw)
            meta: dict[str, str] = {}
            if match:
                for line in match.group(1).strip().splitlines():
                    if ":" in line:
                        key, _, value = line.partition(":")
                        meta[key.strip()] = value.strip()
            desc = meta.get("description", "no description")
            tools = meta.get("tools", "")
            item = f"- **{path.stem}** — {desc}"
            if tools:
                item += f" (tools: {tools})"
            lines.append(item)
        return "\n".join(lines) if lines else "(no skills available)"

    async def run(self):
        self.storage.init_runtime()
        self.agent = self._create_agent()

        initial_prompt = self._load_initial_prompt()
        print("=== Baseline evaluation ===")
        self.storage.set_current_iteration(0)
        self.inner.set_eval_window(0)
        metrics = await self.inner.evaluate_prompt(initial_prompt, candidate_name="baseline")
        print(self.inner.adapter.format_metrics("baseline", metrics))

        session_dir = self._make_session_dir()
        session_dir.mkdir(parents=True, exist_ok=True)
        latest_result: RunnerResult | None = None
        abort_run = False

        iteration = 1
        while True:
            if self.max_iterations is not None and iteration > self.max_iterations:
                print(f"  Max iterations reached ({self.max_iterations}), stopping.")
                self._optimization_stop_code = "safety_iteration_cap_reached"
                self._optimization_stop_reason = "Outer iteration safety cap reached"
                break
            if not self._check_budget():
                if self.budget_mode == "optimizer_cost":
                    self._optimization_stop_code = STATUS_OPTIMIZER_COST_EXHAUSTED
                    self._optimization_stop_reason = "Optimizer cost budget exhausted"
                else:
                    self._optimization_stop_code = "inference_budget_exhausted"
                    self._optimization_stop_reason = "Inference budget exhausted"
                break

            print(f"\n=== Iteration {iteration} ===")
            self.storage.set_current_iteration(iteration)
            self.inner.set_eval_window(iteration)
            self._clear_proposals()
            self._clear_temp()

            meta_prompt = self._build_task_prompt(iteration)
            print("  Calling optimizer for prompt proposals...")
            assert self.agent is not None

            if latest_result is None:
                proposer_result = await self.agent.run(meta_prompt, session_dir=session_dir)
            else:
                proposer_result = await self.agent.continue_run(
                    meta_prompt, session_dir=session_dir, prior_result=latest_result,
                )
            latest_result = proposer_result

            completion_retry_count = 0
            completion_issues = self._check_completion_issues()

            while True:
                if proposer_result.status_code in {
                    STATUS_API_ERROR,
                    STATUS_CONTEXT_OVERFLOW,
                    STATUS_NON_RETRYABLE,
                }:
                    abort_run = True
                    self._stop_after_proposer_failure(
                        iteration=iteration,
                        code=proposer_result.status_code,
                        reason=proposer_result.status_message or proposer_result.status_code,
                        session_dir=session_dir,
                    )
                    break

                if proposer_result.status_code == STATUS_OPTIMIZER_COST_EXHAUSTED:
                    abort_run = True
                    self._optimization_status = "complete"
                    self._optimization_stop_code = STATUS_OPTIMIZER_COST_EXHAUSTED
                    self._optimization_stop_reason = proposer_result.status_message
                    break

                if not completion_issues:
                    break

                print(f"  Completion check failed: {len(completion_issues)} issue(s)")
                for issue in completion_issues:
                    print(f"    - {issue}")

                if completion_retry_count >= self.max_completion_retry:
                    break

                completion_retry_count += 1
                continuation_prompt = self._build_continuation_prompt(
                    meta_prompt=meta_prompt, completion_issues=completion_issues,
                )
                print(
                    f"  Artifact repair retry ({completion_retry_count}/{self.max_completion_retry})..."
                )
                proposer_result = await self.agent.continue_run(
                    continuation_prompt, session_dir=session_dir, prior_result=proposer_result,
                )
                latest_result = proposer_result
                completion_issues = self._check_completion_issues()

            latest_result = proposer_result
            if abort_run:
                print(f"  Stopping: {self._optimization_stop_reason or 'non-retryable error.'}")
                break
            if completion_issues:
                warning = "Completion check still failed after retries: " + "; ".join(completion_issues)
                logger.warning(warning)
                self._append_session_warning(session_dir, warning)
                print(f"  WARNING: {warning}")
                self._stop_after_proposer_failure(
                    iteration=iteration, code="validation_failed", reason=warning, session_dir=session_dir,
                )
                break

            try:
                prompt_files, evolution_metadata = validate_proposals(
                    self.proposals_dir, require_lineage=True,
                    max_candidates=self.max_candidates_per_iteration,
                )
            except ProposalValidationError as exc:
                warning = f"Invalid optimizer output: {exc}"
                logger.warning(warning)
                self._append_session_warning(session_dir, warning)
                print(f"  WARNING: {warning}")
                self._stop_after_proposer_failure(
                    iteration=iteration, code="validation_failed", reason=warning, session_dir=session_dir,
                )
                break

            self._successful_iterations += 1
            print(f"  Got {len(prompt_files)} proposals: {[f.name for f in prompt_files]}")

            best_score_before = self.storage.get_best_score()

            async def _eval_one(prompt_file: Path) -> dict | None:
                try:
                    prompt_text = prompt_file.read_text(encoding="utf-8")
                except FileNotFoundError:
                    logger.warning("Proposal file disappeared: %s", prompt_file.name)
                    return None
                candidate_name = self._unique_candidate_name(prompt_file.stem)
                proposal_metadata = evolution_metadata.get(prompt_file.stem)
                m = await self.inner.evaluate_prompt(
                    prompt_text, candidate_name=candidate_name, proposal_metadata=proposal_metadata,
                )
                print(self.inner.adapter.format_metrics(candidate_name, m))
                cand_dir = self.storage.get_candidate_dir(candidate_name)
                return {
                    "candidate": candidate_name,
                    "hypothesis": proposal_metadata.get("hypothesis") if isinstance(proposal_metadata, dict) else "",
                    "metrics": m,
                    "prompt_path": (cand_dir / "prompt.txt").relative_to(self.storage.runtime_dir).as_posix(),
                    "metrics_path": (cand_dir / "metrics.json").relative_to(self.storage.runtime_dir).as_posix(),
                    "negative_samples_path": (cand_dir / "negative_samples.jsonl").relative_to(self.storage.runtime_dir).as_posix(),
                    "positive_samples_path": (cand_dir / "positive_samples.jsonl").relative_to(self.storage.runtime_dir).as_posix(),
                    "all_samples_path": (cand_dir / "all_samples.jsonl").relative_to(self.storage.runtime_dir).as_posix(),
                }

            eval_results = await asyncio.gather(*[_eval_one(pf) for pf in prompt_files])
            evaluated_candidates: list[dict] = [r for r in eval_results if r is not None]

            self.storage.refresh_current_iteration_prompt_diffs()
            latest_result = await self._run_learn_phase(
                iteration=iteration,
                session_dir=session_dir,
                proposer_result=proposer_result,
                evaluated_candidates=evaluated_candidates,
                best_score_before_iteration=best_score_before,
            )

            await self._compress_agent_history()

            pm = self.storage.primary_metric
            print(f"  Best {pm} so far: {self.storage.get_best_score():.4f}")
            iteration += 1

        # Final held-out test evaluation is handled separately by the caller.
        pm = self.storage.primary_metric
        optimization_call_count = self.inner.client.get_call_count()
        print("\n=== Optimization complete ===")
        print(f"Best {pm}: {self.storage.get_best_score():.4f}")
        self.storage.archive_to_persistent()
        print("Results archived.")

        call_stats = self.inner.client.get_call_stats()
        call_count = self.inner.client.get_call_count()
        if self.storage.persistent_dir.exists():
            run_dirs = [
                d for d in self.storage.persistent_dir.iterdir()
                if d.is_dir() and d.name.startswith("run_")
            ]
            if run_dirs:
                latest_run = max(run_dirs, key=lambda p: p.stat().st_mtime)
                (latest_run / "inference_call_count.txt").write_text(str(call_count))
                outer_calls = self._agent_loop.get_outer_call_count() if self._agent_loop else 0
                outer_usage = self._agent_loop.get_usage_stats() if self._agent_loop else {}
                cost_snapshot = (
                    self._agent_loop.cost_ledger.snapshot() if self._agent_loop else {}
                )
                from dhop.utils.seeding import get_experiment_seed

                (latest_run / "inference_call_counts.json").write_text(
                    json.dumps(
                        {
                            "seed": get_experiment_seed(),
                            "budget_mode": self.budget_mode,
                            "max_inference_calls": self.max_inference_calls,
                            "max_optimizer_cost_usd": self.max_optimizer_cost_usd,
                            "optimization": optimization_call_count,
                            "post_eval": call_count - optimization_call_count,
                            "successful_inference_calls": call_count,
                            "optimizer_calls": outer_calls,
                            "optimizer_token_usage": outer_usage,
                            "optimizer_cost": cost_snapshot,
                            "optimization_status": self._optimization_status,
                            "optimization_stop_code": self._optimization_stop_code,
                            "optimization_stop_reason": self._optimization_stop_reason,
                            "successful_iterations": self._successful_iterations,
                            "proposer_failure_events": self._proposer_failure_events,
                            **call_stats,
                        },
                        ensure_ascii=False, indent=2,
                    ),
                    encoding="utf-8",
                )
        print(f"Inference LLM calls: {call_count}")
        if self._agent_loop:
            print(f"Optimizer calls: {self._agent_loop.get_outer_call_count()}")

    def get_optimization_summary(self) -> dict:
        return {
            "optimization_status": self._optimization_status,
            "optimization_stop_code": self._optimization_stop_code,
            "optimization_stop_reason": self._optimization_stop_reason,
            "successful_iterations": self._successful_iterations,
            "proposer_failure_events": list(self._proposer_failure_events),
        }

    def _stop_after_proposer_failure(self, *, iteration: int, code: str, reason: str, session_dir: Path) -> None:
        event = {"iteration": iteration, "code": code, "reason": reason}
        self._proposer_failure_events.append(event)
        self._optimization_status = "failed" if self._successful_iterations == 0 else "degraded"
        self._optimization_stop_code = code
        self._optimization_stop_reason = f"Stopping optimizer at iteration {iteration} ({code}): {reason}"
        logger.warning(self._optimization_stop_reason)
        self._append_session_warning(session_dir, self._optimization_stop_reason)
        print(f"  WARNING: {self._optimization_stop_reason}")

    def _check_budget(self) -> bool:
        inner_current = self.inner.client.get_call_count()
        outer_current = self._agent_loop.get_outer_call_count() if self._agent_loop else 0
        ledger = self._agent_loop.cost_ledger if self._agent_loop else None

        # In optimizer_cost mode the real limiter is the optimizer USD cost; the
        # inference-call cap is only a safety net.
        if self.budget_mode == "optimizer_cost" and ledger is not None:
            if ledger.exhausted():
                print(
                    f"  Optimizer cost budget exhausted: "
                    f"${ledger.cost_usd:.4f} >= ${ledger.max_cost_usd:.4f}"
                )
                return False
        if self.max_inference_calls is not None:
            if inner_current >= self.max_inference_calls:
                print(f"  Inference budget exhausted: {inner_current} >= {self.max_inference_calls}")
                return False
        if self.max_outer_calls is not None and self._agent_loop is not None:
            if outer_current >= self.max_outer_calls:
                print(f"  Optimizer budget exhausted: {outer_current} >= {self.max_outer_calls}")
                return False

        parts = [f"budget_mode={self.budget_mode}"]
        if self.max_inference_calls is not None:
            remaining = self.max_inference_calls - inner_current
            parts.append(f"inference {inner_current}/{self.max_inference_calls} ({remaining} left)")
        else:
            parts.append(f"inference {inner_current}/∞")
        if self.max_outer_calls is not None:
            remaining = self.max_outer_calls - outer_current
            parts.append(f"optimizer {outer_current}/{self.max_outer_calls} ({remaining} left)")
        else:
            parts.append(f"optimizer {outer_current}/∞")
        if ledger is not None and ledger.max_cost_usd is not None:
            parts.append(
                f"optimizer_cost ${ledger.cost_usd:.4f}/${ledger.max_cost_usd:.4f}"
            )
        print(f"  Budget: {', '.join(parts)}")
        return True

    def _load_initial_prompt(self) -> str:
        prompt = self.inner.initial_prompt_file
        if len(prompt) < 256 and "\n" not in prompt and Path(prompt).exists():
            return Path(prompt).read_text(encoding="utf-8")
        return prompt

    def _clear_proposals(self):
        if self.proposals_dir.exists():
            shutil.rmtree(self.proposals_dir)
        self.proposals_dir.mkdir(parents=True)

    def _clear_temp(self):
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)
        self.temp_dir.mkdir(parents=True)

    def _make_session_dir(self) -> Path:
        return self.storage.get_optimizer_logs_dir() / "optimizer"

    def _unique_candidate_name(self, name: str) -> str:
        if not (self.storage.candidates_dir / name).exists():
            return name
        idx = 1
        while (self.storage.candidates_dir / f"{name}_{idx}").exists():
            idx += 1
        return f"{name}_{idx}"

    def _build_task_prompt(self, iteration: int) -> str:
        template_text = self.task_prompt_file.read_text(encoding="utf-8")
        template_text = template_text.replace(
            "${skills_listing}",
            self._build_skills_listing(_PROJECT_ROOT / "prompts" / "skills"),
        )
        template = Template(template_text)
        return template.safe_substitute(
            iteration=iteration,
            iter_name=f"iter_{iteration:03d}",
            entity_types=", ".join(self.inner.entity_types),
            run_time_path=self.storage.runtime_dir,
            proposals_path=self.proposals_dir,
        )

    def _check_completion_issues(self) -> list[str]:
        try:
            validate_proposals(self.proposals_dir, require_lineage=True)
        except ProposalValidationError as exc:
            return [f"incomplete candidate deliverables: {exc}"]
        return []

    @staticmethod
    def _append_session_warning(session_dir: Path, warning: str):
        summary_path = session_dir / "final_summary.md"
        existing = summary_path.read_text(encoding="utf-8") if summary_path.exists() else "# Optimizer Run Summary\n"
        if "## Validation Warnings" not in existing:
            existing = existing.rstrip() + "\n\n## Validation Warnings\n"
        existing += f"- {warning}\n"
        summary_path.write_text(existing, encoding="utf-8")

    @staticmethod
    def _build_continuation_prompt(*, meta_prompt: str, completion_issues: list[str]) -> str:
        sections = [
            "Your previous turn ended, but the deliverable check did not pass. This turn is an "
            "artifact repair. Do not start over — work directly from the current session and the "
            "runtime filesystem state to fill in the missing deliverables.",
        ]
        if completion_issues:
            issues_text = "\n".join(f"- {item}" for item in completion_issues)
            sections.append(f"Detected incomplete items:\n{issues_text}")
        sections.append(
            "Requirements:\n"
            "1. Only fill in the missing deliverables; you may fix inconsistencies along the way.\n"
            "2. Do not delete already-valid proposals.\n"
            "3. When done, ensure proposals/ contains evaluable candidate prompt files."
        )
        sections.append("The original task prompt follows — continue executing it strictly:\n\n" + meta_prompt)
        return "\n\n".join(sections)

    def _build_learn_prompt(
        self, *, iteration: int, evaluated_candidates: list[dict], best_score_before_iteration: float,
    ) -> str:
        primary_metric = self.storage.primary_metric
        template_text = self.learn_prompt_file.read_text(encoding="utf-8")
        template = Template(template_text)

        table_lines = [
            f"| candidate | {primary_metric} | precision | recall |",
            "|---|---:|---:|---:|",
        ]
        for candidate in evaluated_candidates:
            m = candidate["metrics"]
            table_lines.append(
                "| {candidate} | {primary:.4f} | {precision:.4f} | {recall:.4f} |".format(
                    candidate=candidate["candidate"],
                    primary=float(m.get(primary_metric, 0.0) or 0.0),
                    precision=float(m.get("precision", 0.0) or 0.0),
                    recall=float(m.get("recall", 0.0) or 0.0),
                )
            )

        key_files_lines = [
            "### Key Files",
            "- runtime/history.jsonl — full iteration history",
            "- runtime/best_metrics_summary.txt — current best-metrics summary",
            f"- iter_00{iteration}/candidates — this round's full candidate results",
            "- runtime/research_log.jsonl — structured research log",
            "- candidate_lineage.json / prompt_diff.txt — candidate evolution rationale",
        ]

        rendered = template.safe_substitute(iteration=iteration, primary_metric=primary_metric)
        return (
            rendered
            + "\n\n### Candidate Results\n"
            + "\n".join(table_lines)
            + "\n\n"
            + "\n".join(key_files_lines)
            + "\n"
        )

    async def _run_learn_phase(
        self, *, iteration: int, session_dir: Path, proposer_result: RunnerResult,
        evaluated_candidates: list[dict], best_score_before_iteration: float,
    ) -> RunnerResult:
        if not self.agent or not evaluated_candidates:
            return proposer_result
        learn_prompt = self._build_learn_prompt(
            iteration=iteration, evaluated_candidates=evaluated_candidates,
            best_score_before_iteration=best_score_before_iteration,
        )
        try:
            learn_result = await self.agent.continue_run(
                learn_prompt, session_dir=session_dir, prior_result=proposer_result,
            )
        except Exception as exc:
            warning = f"Learn phase failed: {exc}"
            logger.warning(warning)
            self._append_session_warning(session_dir, warning)
            print(f"  WARNING: {warning}")
            return proposer_result

        if learn_result.status_code != STATUS_OK:
            warning = (
                "Learn phase exited abnormally: "
                f"{learn_result.status_message or learn_result.status_code}"
            )
            logger.warning(warning)
            self._append_session_warning(session_dir, warning)
            print(f"  WARNING: {warning}")
        return learn_result

    async def _compress_agent_history(self) -> None:
        """Summarize the agent's message history after each iteration."""
        if not self._agent_loop:
            return
        try:
            compressor = self._agent_loop.compressor
            await compressor.force_compress(
                self._agent_loop.messages, self._agent_loop.client, self._agent_loop.model,
            )
            print("  Agent message history compressed after iteration.")
        except Exception as exc:
            logger.warning("Forced compression failed (non-fatal): %s", exc)
