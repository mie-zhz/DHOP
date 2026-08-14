"""Command-line entry point for DHOP.

Supports two modes:
- Optimization (default): run the full dual-harness Propose–Evaluate–Learn loop.
- Evaluation only (``--eval-only``): evaluate a single prompt file once.

Example::

    python -m dhop --config config.yaml
    python -m dhop --dataset bc5cdr --eval-only prompts/bc5cdr.md
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from dhop.inference.harness import InnerInferenceHarness, load_config
from dhop.optimizer.runner import OuterOptimizer
from dhop.utils.seeding import seed_everything, set_experiment_seed

# Bundled default seed-prompt template, used when a per-dataset prompt file is
# not found. Keeps the repo self-contained (no external template path).
_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_TEMPLATE_PATH = _PACKAGE_ROOT / "prompts" / "init_prompt.md"
# Bundled generic dataset adapter (loaded by the inner harness via importlib).
_ADAPTER_PATH = _PACKAGE_ROOT / "dhop" / "inference" / "adapter.py"


def _render_init_prompt_from_template(dataset_name: str) -> str:
    """Render the bundled template, substituting the dataset's entity types."""
    if not _DEFAULT_TEMPLATE_PATH.exists():
        raise FileNotFoundError(f"default prompt template not found: {_DEFAULT_TEMPLATE_PATH}")
    template = _DEFAULT_TEMPLATE_PATH.read_text(encoding="utf-8")
    entity_types = _infer_entity_types(dataset_name)
    if "{{entity_types}}" in template:
        types_str = ", ".join(entity_types) if entity_types else ""
        template = template.replace("{{entity_types}}", types_str)
    return template


def _infer_entity_types(dataset_name: str) -> list[str]:
    """Infer the focused entity types (excluding MISC) from the dataset."""
    import json
    import os
    from collections import Counter

    from dhop.inference.adapter import _resolve_data_dir

    all_data_path = _resolve_data_dir(dataset_name) / "runtime_all.json"
    if not all_data_path.exists():
        return []
    with open(all_data_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    counter: Counter[str] = Counter()
    for item in raw_data:
        for ent in item.get("entities", []):
            label = ent.get("label", "").lower().strip()
            if label and label != "misc":
                counter[label] += 1
    return [t for t, _ in counter.most_common(5)]


def _apply_overrides(config: dict, overrides: list[str]) -> None:
    for override in overrides:
        if "=" not in override:
            print(f"Warning: invalid override format '{override}', expected key=value")
            continue
        key_path, value = override.split("=", 1)
        keys = key_path.split(".")
        target = config
        for key in keys[:-1]:
            if key not in target:
                target[key] = {}
            target = target[key]
        try:
            parsed_value = int(value)
        except ValueError:
            try:
                parsed_value = float(value)
            except ValueError:
                if value.lower() == "true":
                    parsed_value = True
                elif value.lower() == "false":
                    parsed_value = False
                else:
                    parsed_value = value
        target[keys[-1]] = parsed_value


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )
    parser = argparse.ArgumentParser(description="DHOP — Dual-Harness Observable Prompt Optimization for NER")
    parser.add_argument("--config", default="config.yaml", help="config file path")
    parser.add_argument(
        "--dataset", type=str, default=None,
        help="dataset name (bc5cdr, conll2003, cross_ner_ai, ...). Selects the generic adapter.",
    )
    parser.add_argument(
        "--eval-only", type=str, default=None,
        help="evaluate a single prompt file once, without running optimization",
    )
    parser.add_argument(
        "--override", action="append", default=[],
        help="override a config key, e.g. outer_harness.max_tokens=16384 (dot-nested)",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="experiment random seed; selects the data split (data/seed_{seed}/) "
             "and seeds method-side randomness (default: experiment.seed or 2026)",
    )
    parser.add_argument(
        "--budget-mode", choices=["inference_calls", "optimizer_cost"], default=None,
        help="budget control mode: cap task-inference calls (inference_calls, "
             "default) or optimizer USD cost (optimizer_cost)",
    )
    parser.add_argument(
        "--inference-budget", type=int, default=None,
        help="max task-inference calls in inference_calls mode (default 2000)",
    )
    parser.add_argument(
        "--optimizer-budget-usd", type=float, default=None,
        help="optimizer cost cap in USD in optimizer_cost mode",
    )
    parser.add_argument(
        "--safety-inference-calls", type=int, default=None,
        help="safety cap on inference calls in optimizer_cost mode (default 100000)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    _apply_overrides(config, args.override)

    # Resolve seed first: it selects the data split and seeds all randomness.
    experiment_cfg = config.setdefault("experiment", {})
    seed = args.seed if args.seed is not None else int(experiment_cfg.get("seed", 2026))
    set_experiment_seed(seed)
    seed_everything(seed)

    # Budget mode resolution (mirrors the shared experiment protocol).
    budget_cfg = config.setdefault("budget", {})
    budget_mode = args.budget_mode or experiment_cfg.get("budget_mode", "inference_calls")
    if budget_mode not in ("inference_calls", "optimizer_cost"):
        raise SystemExit(f"invalid budget_mode: {budget_mode!r}")
    experiment_cfg["budget_mode"] = budget_mode
    if args.inference_budget is not None:
        budget_cfg["max_inference_calls"] = args.inference_budget
    if args.optimizer_budget_usd is not None:
        budget_cfg["max_optimizer_cost_usd"] = args.optimizer_budget_usd
    if args.safety_inference_calls is not None:
        budget_cfg["safety_max_inference_calls"] = args.safety_inference_calls
    if budget_mode == "optimizer_cost":
        # The inference-call cap becomes a generous safety cap; the real
        # limiter is the optimizer USD cost.
        budget_cfg["max_inference_calls"] = int(
            budget_cfg.get("safety_max_inference_calls", 100000)
        )
    else:
        budget_cfg.setdefault("max_inference_calls", 2000)
        budget_cfg.setdefault("max_optimizer_cost_usd", None)

    print(
        f"Seed: {seed} | Budget mode: {budget_mode} | "
        f"max_inference_calls={budget_cfg['max_inference_calls']} | "
        f"max_optimizer_cost_usd={budget_cfg.get('max_optimizer_cost_usd')}"
    )

    if args.dataset:
        import os
        os.environ["DHOP_DATASET"] = args.dataset
        # Resolve the bundled generic adapter by absolute path (importlib loads
        # it from a file path, so this must not depend on the caller's cwd).
        config["dataset"] = {"name": str(_ADAPTER_PATH)}

        prompt_file = f"prompts/{args.dataset.replace('cross_ner_', 'crossner_')}.md"
        if not Path(prompt_file).exists():
            prompt_file = f"prompts/{args.dataset}.md"
        if Path(prompt_file).exists():
            config["prompt"] = prompt_file
        else:
            config["prompt"] = _render_init_prompt_from_template(args.dataset)

    inner = InnerInferenceHarness(config)

    if args.eval_only:
        prompt = Path(args.eval_only).read_text(encoding="utf-8")
        storage = inner.get_storage()
        storage.init_runtime()
        storage.set_current_iteration(0)
        metrics = asyncio.run(inner.evaluate_prompt(prompt, candidate_name="eval"))
        print(inner.adapter.format_metrics_detail(metrics))
    else:
        runner = OuterOptimizer(config, inner)
        asyncio.run(runner.run())


if __name__ == "__main__":
    main()
