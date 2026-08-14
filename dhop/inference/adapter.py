"""Generic dataset adapter, selected via the ``DHOP_DATASET`` environment variable.

Each dataset lives under ``DATA_ROOT_OVERRIDE`` (default ``./data``) and exposes
two JSON splits:

- ``runtime_all.json`` — the optimization set (visible during optimization).
- ``blind_test.json``   — the held-out test set (used only for final evaluation).

- ``data/seed_{seed}/{dataset}/`` — preferred layout produced by
  ``scripts/prepare_seeded_splits.py`` (seed controls the data split).
- ``data/{dataset}/`` — legacy layout without a seed dimension (fallback
  when no seeded split exists).

Each sample is a JSON object with ``text`` and ``entities`` fields, where each
entity has ``text``, ``label``, ``start`` and ``end``.
"""

import json
import os
from collections import Counter
from pathlib import Path
from typing import List

from dhop.inference.base import BaseDataAdapter, Entity, NERSample
from dhop.utils.seeding import get_experiment_seed

_DATA_ROOT = Path(os.environ.get("DATA_ROOT_OVERRIDE", "./data"))


def _resolve_data_dir(ds_name: str) -> Path:
    """Resolve the dataset dir, preferring the seed-scoped layout."""
    rel_path = _DATASET_MAP.get(ds_name, ds_name)
    seeded = _DATA_ROOT / f"seed_{get_experiment_seed()}" / rel_path
    if (seeded / "runtime_all.json").exists():
        return seeded
    return _DATA_ROOT / rel_path


# Dataset name -> data directory (relative to DATA_ROOT_OVERRIDE).
_DATASET_MAP = {
    "cross_ner_ai": "cross_ner/ai",
    "cross_ner_literature": "cross_ner/literature",
    "cross_ner_music": "cross_ner/music",
    "cross_ner_politics": "cross_ner/politics",
    "cross_ner_science": "cross_ner/science",
    "bc5cdr": "bc5cdr",
    "conll2003": "conll2003",
    "few-nerd": "few-nerd",
}

SPLIT_MAP = {
    "single": "runtime_all.json",
    "eval": "blind_test.json",
}


def _infer_focused_types(data_path: Path, top_k: int = 5) -> List[str]:
    """Auto-detect the top entity types from the data, excluding MISC."""
    counter: Counter[str] = Counter()
    for raw_file in ("runtime_all.json", "blind_test.json"):
        f = data_path / raw_file
        if not f.exists():
            continue
        for item in json.loads(f.read_text(encoding="utf-8")):
            for e in item.get("entities", []):
                label = e["label"].lower().strip()
                if label != "misc":
                    counter[label] += 1
    return [t for t, _ in counter.most_common(top_k)]


class Adapter(BaseDataAdapter):
    def __init__(self):
        ds_name = os.environ.get("DHOP_DATASET", "cross_ner_ai")
        self._data_dir = _resolve_data_dir(ds_name)
        self._entity_types = _infer_focused_types(self._data_dir)

    @property
    def entity_types(self) -> List[str]:
        return self._entity_types

    def load(self, split: str = "single") -> List[NERSample]:
        filename = SPLIT_MAP.get(split, f"{split}.json")
        path = self._data_dir / filename
        raw = json.loads(path.read_text(encoding="utf-8"))
        samples: List[NERSample] = []
        for item in raw:
            entities = [
                Entity(text=e["text"], label=e["label"], start=e["start"], end=e["end"])
                for e in item.get("entities", [])
            ]
            samples.append(NERSample(text=item["text"], entities=entities))
        return self.filter_by_types(samples, self._entity_types)
