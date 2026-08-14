#!/usr/bin/env python
"""Download the eight public NER benchmarks used by DHOP from Hugging Face.

Raw datasets are stored with ``save_to_disk`` under ``raw_dataset/`` in the
layout expected by :mod:`dhop.data.sampling`::

    raw_dataset/bc5cdr, conll2003, few-nerd, cross_ner/{ai,literature,music,politics,science}

Usage::

    python scripts/download_datasets.py                    # all datasets
    python scripts/download_datasets.py --datasets bc5cdr,conll2003
    python scripts/download_datasets.py --raw-root /path/to/raw_dataset

If a Hugging Face repo id changes, override it on the command line with
``--hf-id <dataset>=<repo_id>[:<config>]``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import load_dataset

from dhop.data.sampling import DATASETS, DATASET_DIRS

# dataset -> (hf repo id, config name or None)
DEFAULT_HF_IDS = {
    "bc5cdr": ("bigbio/bc5cdr", "bc5cdr_cleaned"),
    "conll2003": ("conll2003", None),
    "cross_ner_ai": ("datahuman/cross_ner", "ai"),
    "cross_ner_literature": ("datahuman/cross_ner", "literature"),
    "cross_ner_music": ("datahuman/cross_ner", "music"),
    "cross_ner_politics": ("datahuman/cross_ner", "politics"),
    "cross_ner_science": ("datahuman/cross_ner", "science"),
    "few-nerd": ("DFKI-SLT/few-nerd", "supervised"),
}


def parse_hf_id_overrides(overrides: list[str]) -> dict[str, tuple[str, str | None]]:
    result = {}
    for item in overrides:
        if "=" not in item:
            raise SystemExit(f"invalid --hf-id '{item}', expected dataset=repo_id[:config]")
        dataset, repo = item.split("=", 1)
        repo_id, _, config = repo.partition(":")
        result[dataset] = (repo_id, config or None)
    return result


def download(dataset: str, raw_root: Path, hf_ids: dict[str, tuple[str, str | None]]) -> Path:
    repo_id, config = hf_ids[dataset]
    out_dir = raw_root / Path(DATASET_DIRS[dataset])
    if out_dir.exists() and (out_dir / "dataset_dict.json").exists():
        print(f"[{dataset}] already present at {out_dir}, skipping")
        return out_dir
    print(f"[{dataset}] loading {repo_id}" + (f" (config={config})" if config else ""))
    kwargs = {"trust_remote_code": True}
    ds = load_dataset(repo_id, config, **kwargs) if config else load_dataset(repo_id, **kwargs)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(out_dir))
    print(f"[{dataset}] saved to {out_dir} ({ {k: len(v) for k, v in ds.items()} })")
    return out_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", default=",".join(DATASETS), help="comma-separated dataset names")
    parser.add_argument("--raw-root", default="raw_dataset", help="output root for raw datasets")
    parser.add_argument(
        "--hf-id", action="append", default=[],
        help="override a HF repo id, e.g. cross_ner_ai=myorg/cross_ner:ai",
    )
    args = parser.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    unknown = [d for d in datasets if d not in DATASETS]
    if unknown:
        raise SystemExit(f"unknown dataset(s): {unknown}; valid: {DATASETS}")
    hf_ids = {**DEFAULT_HF_IDS, **parse_hf_id_overrides(args.hf_id)}

    raw_root = Path(args.raw_root)
    for dataset in datasets:
        download(dataset, raw_root, hf_ids)


if __name__ == "__main__":
    main()
