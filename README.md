# DHOP — Dual-Harness Observable Prompt Optimization for NER

DHOP is a dual-harness framework for optimizing the *system prompt* of a
generative Named Entity Recognition (NER) model. Rather than feeding an
optimizer only a scalar reward, DHOP materializes **diagnostic artifacts**
(sample-level predictions, error records, type-level metrics, candidate
lineage, prompt diffs, and a research log) into a **shared evidence store**,
and lets an LLM-based **outer optimization agent** retrieve and reason over
that evidence to propose improved candidate prompts.

The two harnesses are fully decoupled and communicate *only* through the
shared evidence store:

- The **inner inference harness** runs NER inference under a candidate prompt,
  compares predictions against gold annotations, and writes diagnostic
  artifacts to the store.
- The **outer optimization harness** (an LLM agent with filesystem tools)
  retrieves evidence from the store, proposes a batch of candidate prompts
  (each carrying lineage metadata), and — after the inner harness evaluates
  them — revisits the results to judge whether each edit hypothesis is
  supported, appending conclusions to the research log.

Each round follows a **Propose → Evaluate → Learn** loop, and between rounds
the agent's conversation history is summarized to keep it within the model
context window.

> **Scope of this repository:** code only. It provides the full pipeline from
> dataset download and processing through to reproducing the optimization runs;
> datasets and run artifacts are generated locally by the scripts below and are
> not included in (or uploaded to) the repository.

## Installation

```bash
git clone https://github.com/mie-zhz/DHOP.git
cd DHOP
pip install -r requirements.txt
```

Python 3.10+ is required.

## Configuration

Copy the environment template and fill in your model endpoints:

```bash
cp .env.example .env
```

DHOP uses two models:

- **Inner inference model** — any OpenAI-compatible Chat Completions endpoint
  (e.g. a locally served Qwen). Configured under `llm:` in `config.yaml`.
- **Outer optimizer model** — any Anthropic Messages-API-compatible endpoint.
  Configured under `outer_harness:` in `config.yaml`.

## Data format

Point `DATA_ROOT_OVERRIDE` at a directory of datasets. The preferred layout is
**seed-scoped** (produced by `scripts/prepare_seeded_splits.py`, see below):

```
data/seed_{seed}/{dataset}/runtime_all.json   # optimization set
data/seed_{seed}/{dataset}/blind_test.json    # held-out test set
```

A legacy seed-less layout (`data/{dataset}/...`) is still honoured as a
fallback when no seeded split exists for the current seed.

Each sample is an object with `text` and `entities`; each entity has `text`,
`label`, `start`, `end`:

```json
{
  "text": "BERT set new state-of-the-art results on SQuAD.",
  "entities": [
    {"text": "BERT", "label": "algorithm", "start": 0, "end": 4},
    {"text": "SQuAD", "label": "dataset", "start": 46, "end": 51}
  ]
}
```

Supported dataset names (used with `--dataset`): `bc5cdr`, `conll2003`,
`cross_ner_ai`, `cross_ner_literature`, `cross_ner_music`, `cross_ner_politics`,
`cross_ner_science`, `few-nerd`. The focused entity types are auto-inferred
(top frequency types, excluding MISC).

## Preparing datasets

**1. Download the raw benchmarks from Hugging Face:**

```bash
python scripts/download_datasets.py                        # all 8 datasets -> raw_dataset/
python scripts/download_datasets.py --datasets bc5cdr,conll2003
```

**2. Create the seeded optimization/test splits** (paper protocol: per seed,
sample 700 instances from the merged official splits; first 200 = optimization
set, remaining 500 = held-out test set; annotations filtered to the fixed
focused entity types):

```bash
python scripts/prepare_seeded_splits.py --raw-root raw_dataset --data-root data
# -> data/seed_2026/... through data/seed_2030/... + data/seeded_split_summary.json
```

The seed drives `random.Random(seed)` sampling, so a given seed always
reproduces the same split.

## Quickstart

```bash
# Optimize a prompt (full Propose-Evaluate-Learn loop) under the paper protocol:
# seed 2026 selects the data split and seeds method-side randomness;
# inference budget 2000 task-inference calls.
python -m dhop --config config.yaml --dataset cross_ner_ai \
    --seed 2026 --budget-mode inference_calls --inference-budget 2000

# Same, but controlled by optimizer USD cost instead of inference calls
python -m dhop --config config.yaml --dataset cross_ner_ai \
    --seed 2027 --budget-mode optimizer_cost --optimizer-budget-usd 2.0

# Evaluate a single prompt once, without optimizing
python -m dhop --dataset cross_ner_ai --seed 2026 --eval-only prompts/crossner_ai.md

# Override config keys on the fly
python -m dhop --config config.yaml --dataset bc5cdr \
    --override budget.max_inference_calls=500
```

Results are written under `runtime/` during optimization and archived to
`persistent/run_<id>/` when the run completes. These directories are **run
artifacts generated locally when you execute the pipeline** — they are not part
of this repository, and no datasets, run outputs, or result artifacts are
distributed with the code. The repository provides everything needed to go from
raw data to reproduction: dataset download, seeded splitting, and the
optimization pipeline itself. Budget accounting (seed, budget
mode, actual inference calls, optimizer token usage and USD cost, stop reason)
is written to `persistent/run_<id>/inference_call_counts.json`.

## Budget control modes

Two mutually exclusive control modes, selected by `--budget-mode` or
`experiment.budget_mode`:

- **`inference_calls`** (default) — the controlled budget is the number of
  *task-inference* calls (one call = applying the inference model to one
  optimization instance under a candidate prompt), capped at
  `budget.max_inference_calls` (default 2000). The loop may stop early when
  the remaining budget cannot complete the next indivisible evaluation unit.
- **`optimizer_cost`** — the controlled budget is the optimizer's token cost in
  USD, capped at `budget.max_optimizer_cost_usd` (one in-flight call overshoot
  is allowed). The inference-call limit is raised to the
  `budget.safety_max_inference_calls` safety cap (default 100000).

Unit prices live in `budget.pricing` (USD per 1M tokens) and are configurable;
defaults follow the paper: cached input $0.0028, uncached input $0.14,
output $0.28. The final evaluation on the held-out test set is not counted
toward either budget.

## Random seeds

`--seed` (or `experiment.seed`, default 2026) does two things:

1. selects the seeded data split `data/seed_{seed}/`, so all runs with the
   same seed share identical optimization/test sets; and
2. seeds method-side randomness (`random`, `numpy`) via `seed_everything`.

Note that a fixed seed does not eliminate server-side LLM nondeterminism.

## Shared evidence store layout

When you run the pipeline, the generated `runtime/` directory *is* the shared
evidence store `𝒮`. Its fixed layout is the only contract between the two
harnesses:

```
runtime/
├── iter_000_baseline/candidates/<name>/   ← baseline evaluation
├── iter_001/candidates/<name>/            ← each round's candidates
│   ├── prompt.txt                ← the candidate system prompt
│   ├── metrics.json              ← precision / recall / f1 / per_type
│   ├── all_samples.jsonl         ← every evaluated sample
│   ├── positive_samples.jsonl    ← correctly predicted samples
│   ├── negative_samples.jsonl    ← errors, annotated with missing/extra
│   ├── candidate_lineage.json    ← hypothesis + parent candidates
│   └── prompt_diff.txt           ← unified diff vs. parent prompt
├── proposals/                    ← candidate prompts written each round (cleared per round)
├── history.jsonl                 ← rolling candidate/metrics history
├── research_log.jsonl            ← the optimizer's structured research log
└── best_metrics_summary.txt      ← current best metrics
```

| Artifact | Carries |
|---|---|
| `metrics.json` | Overall P/R/F1 and per-type breakdown |
| `negative_samples.jsonl` | Mis-predicted samples with `missing` and `extra` entities |
| `positive_samples.jsonl` | Correctly predicted samples |
| `all_samples.jsonl` | All samples with input, gold, prediction, raw output |
| `candidate_lineage.json` | Parent candidates, edit hypothesis, expected trade-offs, evidence refs |
| `prompt_diff.txt` | Unified diff between a candidate and its parent prompt |
| `research_log.jsonl` | Hypothesis verdicts, failure patterns, strategies, trade-offs |
| `history.jsonl` | Cross-round candidate scores |

## How it works

1. **Baseline.** The seed prompt is evaluated on the optimization set and its
   artifacts are stored.
2. **Propose.** The outer agent retrieves evidence from the store and writes a
   batch of candidate prompts to `proposals/`, each accompanied by a
   `candidate_lineage.json` entry (parent, hypothesis, expected trade-offs,
   evidence references).
3. **Evaluate.** The inner harness evaluates every candidate in parallel and
   materializes full diagnostic artifacts (incl. prompt diffs vs. parents).
4. **Learn.** The agent judges whether each edit hypothesis was supported,
   records errors fixed / regressions / trade-offs, and appends durable
   conclusions to `research_log.jsonl`.
5. **Repeat** under the inference-call budget (or optimizer-cost cap), then
   archive the store.

## Configuration reference

See `config.yaml`. Key fields:

| Section | Key | Meaning |
|---|---|---|
| `experiment` | `seed` | Random seed (data split selection + method-side randomness) |
| `experiment` | `budget_mode` | `inference_calls` (default) or `optimizer_cost` |
| `budget` | `max_inference_calls` | Max task-inference calls during optimization (null = unbounded) |
| `budget` | `max_optimizer_cost_usd` | Optional optimizer token-cost cap in USD (null = disabled) |
| `budget` | `safety_max_inference_calls` | Inference-call safety cap used in `optimizer_cost` mode |
| `budget` | `pricing` | USD unit prices per 1M tokens for the optimizer cost ledger |
| `outer_harness` | `task_prompt` / `learn_prompt` / `system_prompt` | Prompt templates for the Propose / Learn / system roles |
| `outer_harness` | `max_candidates_per_iteration` | Max candidate prompts proposed per round |
| `method_params.inner_harness` | `eval_sample_ratio` | Rolling evaluation window over the optimization set per round |
| `llm` | `concurrency` / `max_tokens` / `temperature` | Inner inference client parameters |

## Tests

```bash
pytest -q
```

## Citation

If you use DHOP in your research, please cite:

```bibtex
@misc{dhop2026,
  title  = {Observable Prompt Optimization for Generative Named Entity Recognition},
  author = {mie-zhz},
  year   = {2026},
  url    = {https://github.com/mie-zhz/DHOP}
}
```

## License

MIT — see [LICENSE](LICENSE).
