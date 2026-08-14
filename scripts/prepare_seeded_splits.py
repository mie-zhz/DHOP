#!/usr/bin/env python
"""Create seeded optimization/test splits following the paper protocol.

For every seed x dataset: sample 700 instances without replacement from the
merged official splits; the first 200 become the optimization set
(``runtime_all.json``) and the remaining 500 the held-out test set
(``blind_test.json``), written to ``data/seed_{seed}/{dataset}/``.

Usage::

    python scripts/prepare_seeded_splits.py                       # all datasets, seeds 2026-2030
    python scripts/prepare_seeded_splits.py --datasets bc5cdr --seeds 2026
    python scripts/prepare_seeded_splits.py --raw-root raw_dataset --data-root data
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dhop.data.sampling import (
    DATASETS,
    DEFAULT_BLIND_SAMPLES,
    DEFAULT_RUNTIME_SAMPLES,
    DEFAULT_SEEDS,
    FIXED_ENTITY_TYPES,
    write_json,
    write_seeded_splits,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument("--raw-root", default="raw_dataset", help="raw HF datasets (save_to_disk layout)")
    parser.add_argument("--data-root", default="data", help="output root; splits go to seed_{seed}/ subdirs")
    parser.add_argument("--runtime-samples", type=int, default=DEFAULT_RUNTIME_SAMPLES)
    parser.add_argument("--blind-samples", type=int, default=DEFAULT_BLIND_SAMPLES)
    args = parser.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    unknown = [d for d in datasets if d not in DATASETS]
    if unknown:
        raise SystemExit(f"unknown dataset(s): {unknown}; valid: {DATASETS}")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    raw_root = Path(args.raw_root)
    data_root = Path(args.data_root)

    summary = {}
    for dataset in datasets:
        for seed in seeds:
            manifest = write_seeded_splits(
                dataset=dataset,
                seed=seed,
                raw_root=raw_root,
                output_root=data_root,
                runtime_samples=args.runtime_samples,
                blind_samples=args.blind_samples,
            )
            summary[f"{dataset}/seed_{seed}"] = {
                "pool_size": manifest["pool_size"],
                "runtime_samples": manifest["runtime_samples"],
                "blind_samples": manifest["blind_samples"],
                "entity_types": manifest["entity_types"],
            }
            print(
                f"[{dataset} seed={seed}] pool={manifest['pool_size']} "
                f"runtime={manifest['runtime_samples']} blind={manifest['blind_samples']}"
            )

    write_json(
        data_root / "seeded_split_summary.json",
        {
            "seeds": seeds,
            "runtime_samples": args.runtime_samples,
            "blind_samples": args.blind_samples,
            "entity_types": FIXED_ENTITY_TYPES,
            "runs": summary,
        },
    )
    print(f"Wrote {data_root / 'seeded_split_summary.json'}")


if __name__ == "__main__":
    main()
