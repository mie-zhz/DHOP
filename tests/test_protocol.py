"""Tests for the budget-mode / seeding / dataset-sampling protocol."""

from __future__ import annotations

import asyncio
import json

import pytest

from dhop.data import sampling
from dhop.optimizer.cost import OptimizerCostBudgetExhausted, OptimizerCostLedger, Pricing
from dhop.utils.seeding import get_experiment_seed, seed_everything, set_experiment_seed


# ---------------------------------------------------------------- seeding ---

def test_seed_roundtrip_and_default(monkeypatch):
    monkeypatch.delenv("DHOP_SEED", raising=False)
    assert get_experiment_seed() == 2026
    set_experiment_seed(2028)
    assert get_experiment_seed() == 2028


def test_seed_everything_reproducible():
    seed_everything(1234)
    import random

    a = [random.random() for _ in range(8)]
    seed_everything(1234)
    b = [random.random() for _ in range(8)]
    assert a == b


# -------------------------------------------------------------- cost ledger ---

def test_default_usd_pricing_matches_paper():
    ledger = OptimizerCostLedger()
    ledger.record(
        {
            "input_tokens": 1_000_000,          # uncached
            "output_tokens": 1_000_000,
            "cache_read_input_tokens": 1_000_000,
        }
    )
    assert ledger.cost_usd == pytest.approx(0.14 + 0.28 + 0.0028)


def test_pricing_is_configurable():
    ledger = OptimizerCostLedger(
        pricing=Pricing.from_config(
            {"cached_input_usd_per_m": 0.0, "uncached_input_usd_per_m": 1.0, "output_usd_per_m": 2.0}
        )
    )
    ledger.record({"input_tokens": 500_000, "output_tokens": 250_000, "cache_read_input_tokens": 500_000})
    assert ledger.cost_usd == pytest.approx(0.5 + 0.5)


def test_cost_budget_exhaustion_allows_one_call_overshoot():
    ledger = OptimizerCostLedger(max_cost_usd=0.20)

    async def run():
        async with ledger.request_slot():
            ledger.record({"input_tokens": 1_000_000})  # $0.14, still under cap
        assert ledger.cost_usd == pytest.approx(0.14)
        ledger.record({"input_tokens": 500_000})  # overshoot to $0.21 mid-flight
        with pytest.raises(OptimizerCostBudgetExhausted):
            async with ledger.request_slot():
                pass

    asyncio.run(run())


def test_snapshot_schema():
    snap = OptimizerCostLedger().snapshot()
    assert "optimizer_cost_usd" in snap
    assert "pricing_usd_per_m" in snap


# ---------------------------------------------------------------- sampling ---

class _Feat:
    def __init__(self, names):
        self.names = names

    def int2str(self, i):
        return self.names[i]

    @property
    def feature(self):
        return self


class _Split:
    def __init__(self, rows, labels):
        self._rows = rows
        self.features = {"ner_tags": _Feat(["O"] + [f"I-{l}" for l in labels])}

    def __iter__(self):
        return iter(self._rows)

    def __len__(self):
        return len(self._rows)


class _Dict:
    def __init__(self, splits):
        self._splits = splits

    def __getitem__(self, k):
        return self._splits[k]

    def __contains__(self, k):
        return k in self._splits

    def keys(self):
        return self._splits.keys()


def _token_rows(n, tags):
    tokens = [f"tok{i}" for i in range(n)]
    return [{"tokens": tokens, "ner_tags": tags}]


def test_convert_token_dataset_filters_types(monkeypatch, tmp_path):
    rows = _token_rows(4, [0, 1, 1, 0])
    ds = _Dict({"train": _Split(rows, ["PER"])})
    monkeypatch.setattr(
        sampling, "load_from_disk", lambda p: ds
    )
    records = sampling.convert_dataset("cross_ner_ai", tmp_path)
    assert len(records) == 1
    # "PER" is not a cross_ner_ai focused type -> annotation dropped, instance kept
    assert records[0]["entities"] == []
    # tokens joined with a space -> offsets reflect the joining rule
    text = records[0]["text"]
    assert text == "tok0 tok1 tok2 tok3"


def test_write_seeded_splits_reproducible(monkeypatch, tmp_path):
    labels = sampling.FIXED_ENTITY_TYPES["cross_ner_ai"]
    rows = [{"tokens": ["w", f"e{j}", "x"], "ner_tags": [0, 1 + j % len(labels), 0]} for j in range(800)]
    ds = _Dict({"train": _Split(rows, labels)})
    monkeypatch.setattr(sampling, "load_from_disk", lambda p: ds)

    m1 = sampling.write_seeded_splits(
        dataset="cross_ner_ai", seed=2027, raw_root=tmp_path, output_root=tmp_path / "out",
        runtime_samples=10, blind_samples=20,
    )
    m2 = sampling.write_seeded_splits(
        dataset="cross_ner_ai", seed=2027, raw_root=tmp_path, output_root=tmp_path / "out2",
        runtime_samples=10, blind_samples=20,
    )
    assert m1["runtime_raw_indices"] == m2["runtime_raw_indices"]
    assert m1["blind_raw_indices"] == m2["blind_raw_indices"]

    out = tmp_path / "out" / "seed_2027" / "cross_ner" / "ai"
    runtime = json.loads((out / "runtime_all.json").read_text())
    blind = json.loads((out / "blind_test.json").read_text())
    assert len(runtime) == 10 and len(blind) == 20
    assert set(runtime[0].keys()) == {"text", "entities"}


def test_write_seeded_splits_pool_too_small(monkeypatch, tmp_path):
    ds = _Dict({"train": _Split(_token_rows(2, [0, 1]), ["PER"])})
    monkeypatch.setattr(sampling, "load_from_disk", lambda p: ds)
    with pytest.raises(ValueError):
        sampling.write_seeded_splits(
            dataset="bc5cdr", seed=1, raw_root=tmp_path, output_root=tmp_path
        )


# ------------------------------------------------------------ adapter paths ---

def test_adapter_prefers_seeded_layout(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_ROOT_OVERRIDE", str(tmp_path))
    monkeypatch.setenv("DHOP_SEED", "2029")
    monkeypatch.setenv("DHOP_DATASET", "bc5cdr")
    seeded = tmp_path / "seed_2029" / "bc5cdr"
    seeded.mkdir(parents=True)
    (seeded / "runtime_all.json").write_text(
        json.dumps([{"text": "Aspirin treats pain.", "entities": [
            {"text": "Aspirin", "label": "Chemical", "start": 0, "end": 7}]}]),
        encoding="utf-8",
    )
    legacy = tmp_path / "bc5cdr"
    legacy.mkdir()
    (legacy / "runtime_all.json").write_text("[]", encoding="utf-8")

    from dhop.inference.adapter import _resolve_data_dir

    assert _resolve_data_dir("bc5cdr") == seeded

    monkeypatch.setenv("DHOP_SEED", "2030")  # no seeded split for this seed
    assert _resolve_data_dir("bc5cdr") == legacy


# ------------------------------------------------------------ budget mode ----

def _make_runner_budget(config):
    from dhop.optimizer.runner import resolve_budget

    return resolve_budget(config)


def test_budget_resolution_from_config():
    view = _make_runner_budget(
        {
            "experiment": {"budget_mode": "optimizer_cost"},
            "budget": {
                "max_inference_calls": 100000,
                "max_optimizer_cost_usd": 2.5,
                "pricing": {"output_usd_per_m": 0.5},
            },
        }
    )
    assert view["budget_mode"] == "optimizer_cost"
    assert view["max_inference_calls"] == 100000
    assert view["max_optimizer_cost_usd"] == 2.5
    assert view["pricing"].output_usd_per_m == 0.5


def test_budget_mode_defaults():
    view = _make_runner_budget({"budget": {"max_inference_calls": 2000}})
    assert view["budget_mode"] == "inference_calls"
    assert view["max_optimizer_cost_usd"] is None
    assert view["pricing"].uncached_input_usd_per_m == 0.14
