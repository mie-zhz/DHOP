"""Serialized optimizer-cost accounting shared by all agent calls.

Costs are denominated in USD. Unit prices are configurable via the ``budget``
config section (``pricing``); defaults follow the paper (Sec. 4.5):
$0.0028 / $0.14 / $0.28 per 1M tokens for cached input / uncached input / output.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any


class OptimizerCostBudgetExhausted(RuntimeError):
    pass


# Default USD prices per 1M tokens.
DEFAULT_PRICING_USD = {
    "cached_input_usd_per_m": 0.0028,
    "uncached_input_usd_per_m": 0.14,
    "output_usd_per_m": 0.28,
}


@dataclass(frozen=True)
class Pricing:
    cached_input_usd_per_m: float = DEFAULT_PRICING_USD["cached_input_usd_per_m"]
    uncached_input_usd_per_m: float = DEFAULT_PRICING_USD["uncached_input_usd_per_m"]
    output_usd_per_m: float = DEFAULT_PRICING_USD["output_usd_per_m"]

    @classmethod
    def from_config(cls, pricing_cfg: Any | None = None) -> "Pricing":
        cfg = dict(pricing_cfg or {})
        return cls(
            cached_input_usd_per_m=float(cfg.get("cached_input_usd_per_m", DEFAULT_PRICING_USD["cached_input_usd_per_m"])),
            uncached_input_usd_per_m=float(cfg.get("uncached_input_usd_per_m", DEFAULT_PRICING_USD["uncached_input_usd_per_m"])),
            output_usd_per_m=float(cfg.get("output_usd_per_m", DEFAULT_PRICING_USD["output_usd_per_m"])),
        )


def _usage_int(usage: Any, key: str) -> int:
    if usage is None:
        return 0
    value = usage.get(key, 0) if isinstance(usage, dict) else getattr(usage, key, 0)
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


class OptimizerCostLedger:
    """One ledger for parent, workers and compression, with one-call overshoot."""

    def __init__(self, max_cost_usd: float | None = None, pricing: Pricing | None = None):
        self.max_cost_usd = float(max_cost_usd) if max_cost_usd is not None else None
        self.pricing = pricing or Pricing()
        self._request_lock = asyncio.Lock()
        self.input_tokens = 0
        self.output_tokens = 0
        self.cache_read_input_tokens = 0
        self.cache_creation_input_tokens = 0
        self.successes = 0

    @property
    def cost_usd(self) -> float:
        uncached = self.input_tokens + self.cache_creation_input_tokens
        return (
            self.cache_read_input_tokens * self.pricing.cached_input_usd_per_m
            + uncached * self.pricing.uncached_input_usd_per_m
            + self.output_tokens * self.pricing.output_usd_per_m
        ) / 1_000_000

    def exhausted(self) -> bool:
        return self.max_cost_usd is not None and self.cost_usd >= self.max_cost_usd

    @asynccontextmanager
    async def request_slot(self):
        async with self._request_lock:
            if self.exhausted():
                raise OptimizerCostBudgetExhausted(
                    f"Optimizer cost exhausted: {self.cost_usd:.9f} >= "
                    f"{self.max_cost_usd:.9f} USD"
                )
            yield

    def record(self, usage: Any) -> None:
        self.input_tokens += _usage_int(usage, "input_tokens")
        self.output_tokens += _usage_int(usage, "output_tokens")
        self.cache_read_input_tokens += _usage_int(usage, "cache_read_input_tokens")
        self.cache_creation_input_tokens += _usage_int(usage, "cache_creation_input_tokens")
        self.successes += 1

    def snapshot(self) -> dict:
        uncached = self.input_tokens + self.cache_creation_input_tokens
        cached = self.cache_read_input_tokens
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_input_tokens": cached,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
            "cached_input_tokens": cached,
            "uncached_input_tokens": uncached,
            "raw_input_tokens": cached + uncached,
            "total_tokens": cached + uncached + self.output_tokens,
            "optimizer_cost_usd": self.cost_usd,
            "pricing_usd_per_m": {
                "cached_input": self.pricing.cached_input_usd_per_m,
                "uncached_input": self.pricing.uncached_input_usd_per_m,
                "output": self.pricing.output_usd_per_m,
            },
            "cache_telemetry_available": True,
            "successes": self.successes,
        }
