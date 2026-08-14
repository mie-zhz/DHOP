from __future__ import annotations

import json
from pathlib import Path


class ProposalValidationError(ValueError):
    pass


def validate_proposals(
    proposals_dir: Path,
    *,
    require_lineage: bool = True,
    max_candidates: int | None = None,
) -> tuple[list[Path], dict[str, dict]]:
    """Validate that ``proposals/`` contains candidate prompts and lineage.

    Returns a tuple ``(prompt_files, lineage_metadata)``. Candidate lineage is
    always required (the main method materializes full diagnostic artifacts).
    """
    if not proposals_dir.exists():
        raise ProposalValidationError(f"proposals directory does not exist: {proposals_dir}")

    prompt_files = sorted(
        path
        for path in proposals_dir.iterdir()
        if path.is_file() and path.suffix in {".txt", ".md"} and path.name != "candidate_lineage.json"
    )
    if not prompt_files:
        raise ProposalValidationError("no candidate prompt files found under proposals/")
    if max_candidates is not None:
        if max_candidates < 1:
            raise ProposalValidationError("max_candidates must be >= 1")
        prompt_files = prompt_files[:max_candidates]

    proposal_names = [path.stem for path in prompt_files]
    for path in prompt_files:
        if not path.read_text(encoding="utf-8").strip():
            raise ProposalValidationError(f"candidate prompt is empty: {path.name}")

    lineage_path = proposals_dir / "candidate_lineage.json"
    if not require_lineage:
        if not lineage_path.exists():
            return prompt_files, {}
        try:
            lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return prompt_files, {}
        if not isinstance(lineage, dict):
            return prompt_files, {}
        return prompt_files, {
            name: metadata
            for name, metadata in lineage.items()
            if name in proposal_names and isinstance(metadata, dict)
        }

    if not lineage_path.exists():
        raise ProposalValidationError("missing proposals/candidate_lineage.json")
    try:
        lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ProposalValidationError(f"candidate_lineage.json is not valid JSON: {exc}") from exc
    if not isinstance(lineage, dict):
        raise ProposalValidationError("candidate_lineage.json top level must be an object")

    return prompt_files, {
        name: metadata
        for name, metadata in lineage.items()
        if name in proposal_names and isinstance(metadata, dict)
    }
