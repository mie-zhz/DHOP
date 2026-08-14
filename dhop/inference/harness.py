"""The inner inference harness.

Given a candidate prompt, the inner inference harness runs NER inference on the
optimization set, compares predictions against gold annotations, produces
sample-level records, error records, and overall/type-level metrics, and
materializes them into the shared evidence store. It operates independently of
the outer optimizer: it does not participate in candidate generation nor
presuppose how its outputs will be used.
"""

import importlib.util
import logging
from collections import Counter
from pathlib import Path
from typing import List

import yaml
from dotenv import find_dotenv, load_dotenv

from dhop.evidence_store.store import EvidenceStore
from dhop.inference.base import BaseDataAdapter, NERSample
from dhop.llm.client import LLMClient
from dhop.inference.ner_inference import run_ner_inference

logger = logging.getLogger(__name__)


def load_config(config_path: str = "config.yaml") -> dict:
    """Load a YAML config file, discovering a neighbouring ``.env`` first."""
    config_file = Path(config_path).resolve()
    dotenv_path = config_file.parent / ".env"
    if dotenv_path.exists():
        load_dotenv(dotenv_path=dotenv_path, override=False)
    else:
        discovered = find_dotenv(filename=".env", usecwd=True)
        if discovered:
            load_dotenv(dotenv_path=discovered, override=False)
    with open(config_file, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_adapter_module(module_path: str):
    """Dynamically import a dataset adapter module from a file path."""
    path = Path(module_path)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class InnerInferenceHarness:
    """Run NER inference and evaluation for a candidate prompt."""

    def __init__(self, config: dict):
        self.client = LLMClient(config["llm"])

        storage_cfg = config["storage"]
        self.storage = EvidenceStore(
            runtime_dir=storage_cfg["runtime_dir"],
            persistent_dir=storage_cfg["persistent_dir"],
            logs_dir=storage_cfg.get("logs_dir"),
            run_id=storage_cfg.get("run_id"),
        )

        dataset_cfg = config["dataset"]
        adapter_module = _load_adapter_module(dataset_cfg["name"])
        adapter = adapter_module.Adapter()
        self.adapter: BaseDataAdapter = adapter

        self.optimization_samples: List[NERSample] = adapter.load(split="single")
        self.eval_samples: List[NERSample] = adapter.load(split="eval")

        method_params = config.get("method_params", {})
        inner_cfg = method_params.get("inner_harness", {})
        self.eval_sample_ratio: float = float(inner_cfg.get("eval_sample_ratio", 1.0))

        self._current_eval_samples: List[NERSample] = self.optimization_samples
        self._current_window_start: int = 0

        self.entity_types: List[str] = adapter.entity_types

        self.storage.primary_metric = adapter.primary_metric
        self.storage.set_dataset_summary(self._build_dataset_summary(self.optimization_samples))

        self.initial_prompt_file: str = config["prompt"]

        logger.info(
            "InnerInferenceHarness initialized: adapter=%s, optimization_samples=%d, "
            "eval_samples=%d, entity_types=%s, eval_sample_ratio=%.2f",
            dataset_cfg["name"], len(self.optimization_samples), len(self.eval_samples),
            self.entity_types, self.eval_sample_ratio,
        )

    def set_eval_window(self, iteration: int):
        """Set the rolling evaluation sample window for the given iteration.

        The window is a contiguous chunk of optimization_samples that advances
        by window_size each iteration, wrapping around at the end. All
        candidates in the same iteration see the same window.
        """
        ratio = self.eval_sample_ratio
        total = len(self.optimization_samples)
        if total == 0 or ratio >= 1.0:
            self._current_eval_samples = self.optimization_samples
            return
        window_size = max(1, min(int(total * ratio), total))
        start = (iteration * window_size) % total
        if start + window_size <= total:
            self._current_eval_samples = self.optimization_samples[start:start + window_size]
        else:
            self._current_eval_samples = (
                self.optimization_samples[start:]
                + self.optimization_samples[:start + window_size - total]
            )
        self._current_window_start = start
        logger.info(
            "Eval window for iteration %d: samples[%d:%d] (%d/%d, ratio=%.2f)",
            iteration, start, start + window_size, len(self._current_eval_samples), total, ratio,
        )

    @staticmethod
    def _build_dataset_summary(samples: List[NERSample]) -> dict:
        type_counter: Counter[str] = Counter()
        total_entities = 0
        for sample in samples:
            for entity in sample.entities:
                type_counter[entity.label] += 1
                total_entities += 1
        return {
            "total_samples": len(samples),
            "total_entities": total_entities,
            "per_type": dict(sorted(type_counter.items())),
        }

    async def evaluate_prompt(
        self,
        prompt: str,
        candidate_name: str,
        proposal_metadata: dict | None = None,
    ) -> dict:
        """Evaluate a single prompt and persist full results to the evidence store."""
        metrics, positive_samples, negative_samples, all_samples = await self._evaluate_on_samples(
            prompt, self._current_eval_samples
        )
        if self.eval_sample_ratio < 1.0:
            metrics["eval_window_start"] = self._current_window_start
            metrics["eval_window_ratio"] = self.eval_sample_ratio
            metrics["eval_window_size"] = len(self._current_eval_samples)
            metrics["eval_total_samples"] = len(self.optimization_samples)

        self.storage.save_iteration(
            candidate_name=candidate_name,
            prompt=prompt,
            metrics=metrics,
            positive_samples=positive_samples,
            negative_samples=negative_samples,
            all_samples=all_samples,
            proposal_metadata=proposal_metadata,
        )
        logger.info(self.adapter.format_metrics(candidate_name, metrics))
        return metrics

    async def evaluate_prompt_on_eval(self, prompt: str) -> dict:
        """Evaluate the best prompt on the held-out test set and persist it."""
        metrics, positive_samples, negative_samples, all_samples = await self._evaluate_on_samples(
            prompt, self.eval_samples
        )
        self.storage.save_final_eval_evaluation(
            prompt=prompt,
            metrics=metrics,
            positive_samples=positive_samples,
            negative_samples=negative_samples,
            all_samples=all_samples,
        )
        return metrics

    async def _evaluate_on_samples(
        self,
        prompt: str,
        samples: List[NERSample],
    ) -> tuple[dict, list, list, list]:
        raw_responses, predictions = await run_ner_inference(
            self.client, samples, prompt,
            adapter=self.adapter,
        )
        references = [sample.entities for sample in samples]
        metrics = self.adapter.evaluate(predictions, references)
        positive_samples, negative_samples = self.adapter.classify_samples(
            samples, raw_responses, predictions, references
        )
        all_samples = []
        for sample, raw_response, pred_entities in zip(samples, raw_responses, predictions):
            all_samples.append({
                "text": sample.text,
                "raw_response": raw_response,
                "predicted": [{"text": e.text, "label": e.label} for e in pred_entities],
                "expected": [{"text": e.text, "label": e.label} for e in sample.entities],
            })
        return metrics, positive_samples, negative_samples, all_samples

    def get_storage(self) -> EvidenceStore:
        return self.storage
