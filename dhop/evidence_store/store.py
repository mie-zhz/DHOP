"""The shared evidence store.

Implements the shared evidence store 𝒮 of DHOP: a directory that is the only
stable contract between the inner inference harness and the outer optimizer.
The store owns the runtime directory layout, persists diagnostic artifacts for
each evaluated candidate (prompt, metrics, sample records, lineage, prompt
diffs, the research log), tracks the best-scoring candidate, and archives the
full run to a persistent directory when optimization completes.

This is the *full diagnostic artifacts* configuration of the paper: correct
predictions, full sample records, type-level metrics, candidate lineage,
prompt diffs and the research log are always materialized.
"""

import difflib
import json
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class EvidenceStore:
    """Manages the runtime evidence store and its persistent archive."""

    def __init__(
        self,
        runtime_dir: str,
        persistent_dir: str,
        logs_dir: str | None = None,
        run_id: str | None = None,
    ):
        self.runtime_dir = Path(runtime_dir)
        self.persistent_dir = Path(persistent_dir)
        self.logs_dir = Path(logs_dir) if logs_dir else PROJECT_ROOT / "logs" / "optimizer_runs"
        self.current_run_id: Optional[str] = run_id
        self.primary_metric: str = "f1"
        self._best_score: Optional[float] = None
        self.current_iteration: Optional[int] = None
        self.dataset_summary: Optional[dict] = None

    # ------------------------------------------------------------------
    # Runtime lifecycle
    # ------------------------------------------------------------------

    def init_runtime(self):
        """Recreate the runtime directory and reset the best-score cache."""
        self.current_run_id = self.current_run_id or self._new_run_id()
        if self.runtime_dir.exists():
            try:
                shutil.rmtree(self.runtime_dir, onerror=lambda fn, path, exc: None)
            except Exception:
                pass
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.get_optimizer_logs_dir().mkdir(parents=True, exist_ok=True)
        self._init_research_log()
        self._best_score = None
        self.current_iteration = None
        self._write_best_metrics_summary()

    @staticmethod
    def _new_run_id() -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{timestamp}_{uuid.uuid4().hex[:12]}"

    def set_dataset_summary(self, dataset_summary: dict):
        self.dataset_summary = dict(dataset_summary)
        self._write_best_metrics_summary()

    # ------------------------------------------------------------------
    # Path helpers
    # ------------------------------------------------------------------

    @property
    def candidates_dir(self) -> Path:
        if self.current_iteration is None:
            raise ValueError("current_iteration is not set")
        return self.get_iteration_dir(self.current_iteration) / "candidates"

    def get_iteration_dir(self, iteration: int) -> Path:
        if iteration == 0:
            return self.runtime_dir / "iter_000_baseline"
        return self.runtime_dir / f"iter_{iteration:03d}"

    def get_optimizer_logs_dir(self) -> Path:
        run_id = self.current_run_id or self._new_run_id()
        return self.logs_dir / f"run_{run_id}"

    def set_current_iteration(self, iteration: int):
        self.current_iteration = iteration
        (self.get_iteration_dir(iteration) / "candidates").mkdir(parents=True, exist_ok=True)

    def get_candidate_dir(self, candidate_name: str) -> Path:
        cand_dir = self.candidates_dir / candidate_name
        cand_dir.mkdir(parents=True, exist_ok=True)
        return cand_dir

    # ------------------------------------------------------------------
    # Per-candidate persistence (full diagnostic artifacts)
    # ------------------------------------------------------------------

    def save_iteration(
        self,
        candidate_name: str,
        prompt: str,
        metrics: dict,
        positive_samples: list,
        negative_samples: list,
        all_samples: list,
        proposal_metadata: Optional[dict] = None,
    ):
        """Persist all diagnostic artifacts for one evaluated candidate.

        Writes the prompt, full metrics (incl. per-type), correct / incorrect /
        all sample records, candidate lineage and prompt diff, then updates the
        rolling history and best-metrics summary.
        """
        cand_dir = self.get_candidate_dir(candidate_name)

        (cand_dir / "prompt.txt").write_text(prompt, encoding="utf-8")

        with open(cand_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)

        self._write_jsonl(cand_dir / "positive_samples.jsonl", positive_samples)
        self._write_jsonl(cand_dir / "all_samples.jsonl", all_samples)
        self._write_jsonl(cand_dir / "negative_samples.jsonl", negative_samples)

        current_score = metrics.get(self.primary_metric, 0.0)
        if current_score > self.get_best_score():
            self._best_score = current_score

        evolution_payload = self._normalize_proposal_metadata(proposal_metadata)

        prompt_path = (cand_dir / "prompt.txt").relative_to(self.runtime_dir).as_posix()
        history_entry = {
            "iteration": self.current_iteration if self.current_iteration is not None else -1,
            "candidate": candidate_name,
            "prompt_path": prompt_path,
            "based_on_candidates": (
                evolution_payload.get("based_on_candidates")
                if evolution_payload and evolution_payload.get("based_on_candidates")
                else None
            ),
            **{
                k: v
                for k, v in metrics.items()
                if not isinstance(v, dict) and k not in {"total_pred", "total_true", "total_correct"}
            },
        }
        self._prepend_jsonl_entry(self.runtime_dir / "history.jsonl", history_entry)

        if evolution_payload is not None:
            with open(cand_dir / "candidate_lineage.json", "w", encoding="utf-8") as f:
                json.dump(evolution_payload, f, ensure_ascii=False, indent=2)
            self._write_candidate_prompt_diffs(
                candidate_name=candidate_name,
                current_prompt=prompt,
                based_on_candidates=evolution_payload.get("based_on_candidates", []),
            )

        self._write_best_metrics_summary()

    def save_final_eval_evaluation(
        self,
        prompt: str,
        metrics: dict,
        positive_samples: list,
        negative_samples: list,
        all_samples: list,
    ):
        """Persist the final held-out test evaluation without touching history."""
        eval_dir = self.runtime_dir / "final_eval"
        eval_dir.mkdir(parents=True, exist_ok=True)

        (eval_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        with open(eval_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)

        self._write_jsonl(eval_dir / "positive_samples.jsonl", positive_samples)
        self._write_jsonl(eval_dir / "all_samples.jsonl", all_samples)
        self._write_jsonl(eval_dir / "negative_samples.jsonl", negative_samples)

    def refresh_current_iteration_prompt_diffs(self):
        """Backfill any missing prompt diffs after a full iteration is saved."""
        if self.current_iteration is None:
            return
        iteration_dir = self.get_iteration_dir(self.current_iteration)
        candidates_dir = iteration_dir / "candidates"
        if not candidates_dir.exists():
            return

        for candidate_dir in sorted(p for p in candidates_dir.iterdir() if p.is_dir()):
            lineage_path = candidate_dir / "candidate_lineage.json"
            prompt_path = candidate_dir / "prompt.txt"
            if not lineage_path.exists() or not prompt_path.exists():
                continue
            try:
                lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            lineage = self._normalize_proposal_metadata(lineage)
            if lineage is None:
                continue
            self._write_candidate_prompt_diffs(
                candidate_name=candidate_dir.name,
                current_prompt=prompt_path.read_text(encoding="utf-8"),
                based_on_candidates=lineage.get("based_on_candidates", []),
            )

    # ------------------------------------------------------------------
    # Best-score / history
    # ------------------------------------------------------------------

    def get_best_score(self) -> float:
        if self._best_score is not None:
            return self._best_score
        history = self.read_history()
        if not history:
            return 0.0
        scores = [self._coerce_metric_value(entry.get(self.primary_metric, 0.0)) for entry in history]
        scores = [score for score in scores if score is not None]
        if not scores:
            return 0.0
        self._best_score = max(scores)
        return self._best_score

    def get_best_candidate_record(self) -> Optional[dict]:
        history = self.read_history()
        if not history:
            return None
        valid_history = [
            entry
            for entry in history
            if self._coerce_metric_value(entry.get(self.primary_metric, 0.0)) is not None
        ]
        if not valid_history:
            return None
        return max(
            valid_history,
            key=lambda entry: self._coerce_metric_value(entry.get(self.primary_metric, 0.0)) or 0.0,
        )

    def get_best_prompt_path(self) -> Optional[Path]:
        best_record = self.get_best_candidate_record()
        if not best_record:
            return None
        prompt_path = best_record.get("prompt_path")
        if not prompt_path:
            return None
        return self.runtime_dir / prompt_path

    def read_history(self) -> List[dict]:
        history_path = self.runtime_dir / "history.jsonl"
        if not history_path.exists():
            return []
        entries = []
        with open(history_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))
        return list(reversed(entries))

    # ------------------------------------------------------------------
    # Archive
    # ------------------------------------------------------------------

    def archive_to_persistent(self):
        """Copy the runtime store to ``persistent/run_<id>/`` then drop runtime."""
        if not self.runtime_dir.exists():
            return
        self.persistent_dir.mkdir(parents=True, exist_ok=True)
        run_id = self.current_run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        archive_dir = self.persistent_dir / f"run_{run_id}"
        shutil.copytree(self.runtime_dir, archive_dir)
        shutil.rmtree(self.runtime_dir)
        self._best_score = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _coerce_metric_value(value) -> Optional[float]:
        if value is None or isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            return float(value)
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _write_jsonl(path: Path, data: list):
        with open(path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    @staticmethod
    def _prepend_jsonl_entry(path: Path, entry: dict):
        new_line = json.dumps(entry, ensure_ascii=False) + "\n"
        old_content = path.read_text(encoding="utf-8") if path.exists() else ""
        path.write_text(new_line + old_content, encoding="utf-8")

    def _init_research_log(self):
        (self.runtime_dir / "research_log.jsonl").touch()

    def _normalize_proposal_metadata(self, proposal_metadata: Optional[dict]) -> Optional[dict]:
        """Normalize candidate lineage metadata, keeping the fields most useful
        for causal attribution."""
        if not proposal_metadata or not isinstance(proposal_metadata, dict):
            return None
        normalized = {}

        based_on = proposal_metadata.get("based_on_candidates")
        if isinstance(based_on, str):
            based_on = [based_on]
        if isinstance(based_on, list):
            values = [item.strip() for item in based_on if isinstance(item, str) and item.strip()]
            if values:
                normalized["based_on_candidates"] = values

        for key in ("observed_failure_patterns", "change_summary", "evidence_refs"):
            value = proposal_metadata.get(key)
            if isinstance(value, str):
                value = [value]
            if isinstance(value, list):
                values = [item.strip() for item in value if isinstance(item, str) and item.strip()]
                if values:
                    normalized[key] = values

        for key in ("hypothesis", "expected_tradeoff"):
            value = proposal_metadata.get(key)
            if isinstance(value, str) and value.strip():
                normalized[key] = value.strip()

        for key, value in proposal_metadata.items():
            if key in normalized or key in {
                "based_on_candidates",
                "observed_failure_patterns",
                "change_summary",
                "hypothesis",
                "expected_tradeoff",
                "evidence_refs",
            }:
                continue
            if isinstance(key, str) and isinstance(value, (str, int, float, bool, list, dict, type(None))):
                normalized[key] = value

        return normalized or None

    def _write_candidate_prompt_diffs(
        self,
        candidate_name: str,
        current_prompt: str,
        based_on_candidates: List[str],
    ):
        if not based_on_candidates:
            return
        diff_sections = []
        current_iteration = self.current_iteration if self.current_iteration is not None else 0
        current_relpath = f"{self.get_iteration_dir(current_iteration).name}/candidates/{candidate_name}/prompt.txt"
        current_lines = current_prompt.splitlines(keepends=True)

        for parent_name in based_on_candidates:
            parent_path = self._find_candidate_prompt_path(parent_name)
            if parent_path is None or not parent_path.exists():
                continue
            parent_prompt = parent_path.read_text(encoding="utf-8")
            parent_lines = parent_prompt.splitlines(keepends=True)
            diff = difflib.unified_diff(
                parent_lines,
                current_lines,
                fromfile=str(parent_path.relative_to(self.runtime_dir)),
                tofile=current_relpath,
            )
            diff_text = "".join(diff)
            if diff_text:
                diff_sections.append(f"=== {parent_name} -> {candidate_name} ===\n{diff_text}")

        if not diff_sections:
            return
        candidate_dir = self.get_candidate_dir(candidate_name)
        with open(candidate_dir / "prompt_diff.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(diff_sections).rstrip() + "\n")

    def _find_candidate_prompt_path(self, candidate_name: str) -> Optional[Path]:
        history = self.read_history()
        for entry in reversed(history):
            if entry.get("candidate") != candidate_name:
                continue
            iteration = entry.get("iteration", 0)
            prompt_path = self.get_iteration_dir(iteration) / "candidates" / candidate_name / "prompt.txt"
            if prompt_path.exists():
                return prompt_path
        return None

    def _collect_candidate_records(self) -> List[dict]:
        records = []
        for iteration_dir in sorted(self.runtime_dir.glob("iter_*")):
            candidates_dir = iteration_dir / "candidates"
            if not candidates_dir.exists():
                continue
            for candidate_dir in sorted(p for p in candidates_dir.iterdir() if p.is_dir()):
                metrics_path = candidate_dir / "metrics.json"
                prompt_path = candidate_dir / "prompt.txt"
                if not metrics_path.exists() or not prompt_path.exists():
                    continue
                try:
                    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    continue
                records.append({
                    "iteration_dir": iteration_dir.name,
                    "candidate": candidate_dir.name,
                    "prompt_path": prompt_path.relative_to(self.runtime_dir).as_posix(),
                    "metrics_path": metrics_path.relative_to(self.runtime_dir).as_posix(),
                    "metrics": metrics,
                })
        return records

    @staticmethod
    def _fmt_score(value: Optional[float]) -> str:
        return "N/A" if value is None else f"{value:.4f}"

    @staticmethod
    def _fmt_ratio(count: int, total: int) -> str:
        if total <= 0:
            return "0.00%"
        return f"{(count / total) * 100:.2f}%"

    def _write_best_metrics_summary(self):
        summary_path = self.runtime_dir / "best_metrics_summary.txt"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        records = self._collect_candidate_records()

        lines = ["# Best Metrics Summary", ""]

        if self.dataset_summary:
            lines.extend([
                "## Eval Dataset Stats",
                f"total_samples: {self.dataset_summary.get('total_samples', 0)}",
                f"total_entities: {self.dataset_summary.get('total_entities', 0)}",
            ])
            per_type = self.dataset_summary.get("per_type", {})
            if per_type:
                lines.append("per_type:")
                total_entities = self.dataset_summary.get("total_entities", 0)
                for entity_type, count in sorted(per_type.items()):
                    ratio = self._fmt_ratio(count, total_entities)
                    lines.append(f"  - {entity_type}: count={count}, ratio={ratio}")
            lines.append("")

        if not records:
            lines.extend([
                "## Overall Best",
                "no evaluated candidates yet",
                "",
                "## Per-type Best F1",
                "no evaluated candidates yet",
                "",
            ])
            summary_path.write_text("\n".join(lines), encoding="utf-8")
            return

        overall_metric_keys = ("f1", "precision", "recall")
        lines.append("## Overall Best")
        for metric_key in overall_metric_keys:
            best_record = max(records, key=lambda record: record["metrics"].get(metric_key, float("-inf")))
            best_value = best_record["metrics"].get(metric_key)
            lines.extend([
                f"{metric_key}: {self._fmt_score(best_value)}",
                f"prompt_path: {best_record['prompt_path']}",
                f"metrics_path: {best_record['metrics_path']}",
            ])

        all_types = sorted({
            entity_type
            for record in records
            for entity_type in record["metrics"].get("per_type", {}).keys()
        })

        lines.extend(["", "## Per-type Best F1"])
        if not all_types:
            lines.append("no per-type metrics found")
        else:
            for entity_type in all_types:
                typed_records = [
                    record for record in records
                    if entity_type in record["metrics"].get("per_type", {})
                ]
                if not typed_records:
                    continue
                best_record = max(
                    typed_records,
                    key=lambda record: record["metrics"]["per_type"][entity_type].get("f1", float("-inf")),
                )
                best_value = best_record["metrics"]["per_type"][entity_type].get("f1")
                lines.extend([
                    f"{entity_type}: {self._fmt_score(best_value)}",
                    f"prompt_path: {best_record['prompt_path']}",
                    f"metrics_path: {best_record['metrics_path']}",
                ])

        summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
