"""Experiment-wide random-seed handling.

The seed controls two things (paper protocol, Sec. 4.1):
- which seeded data split is loaded (``data/seed_{seed}/...``), and
- all method-side randomness inside a run (Python ``random`` / ``numpy``).

Server-side LLM nondeterminism is not eliminated by the seed; the inference
model runs at a fixed temperature for that reason.
"""

from __future__ import annotations

import os
import random

_ENV_VAR = "DHOP_SEED"
DEFAULT_SEED = 2026


def get_experiment_seed() -> int:
    raw = os.environ.get(_ENV_VAR)
    if raw is None or raw == "":
        return DEFAULT_SEED
    return int(raw)


def set_experiment_seed(seed: int) -> None:
    os.environ[_ENV_VAR] = str(seed)


def seed_everything(seed: int) -> None:
    """Seed global RNGs used by the experiment code."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed % (2**32))
    except ImportError:
        pass
