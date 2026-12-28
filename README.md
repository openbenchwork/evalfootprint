# evalfootprint

**Predict exactly how much prediction data Hugging Face `Trainer` retains during evaluation, and generate verified, smaller metric-preserving evaluation configurations.**

Long training runs can finish and then fail during their first evaluation because `Trainer` accumulates full logits of shape `[examples, sequence_length, vocabulary_size]` — the published support report attempted a **149 GiB** allocation for `(22162, 36, 50265)` float32. `evalfootprint` gives a configuration-specific retained-prediction timeline across every `EvalLoopContainer` accumulation boundary, reproduces the published allocation exactly, verifies four compact metric-preserving reductions (`top1_accuracy`, `topk_accuracy`, `token_accuracy`, `token_nll`) against full-logit references, plans ≥95% retained-storage reductions for large vocabularies, and abstains on arbitrary/unsupported metric implementations.

> **Scope:** `prediction_storage_only`. Every report states this explicitly. The planner estimates retained prediction storage; it does **not** claim total GPU or CPU memory safety (model weights, activations, gradients, optimizer state, and temporary allocations are outside scope).

## Gate result — PASS

Pre-registered criteria in [`GATE.md`](GATE.md) were copied verbatim from `proposals/batch-11-codex.md` (§1 EvalFootprint) before implementation; [`gate.lock.json`](gate.lock.json) pins thresholds, counts, seeds, and scope. Checked-in reports are generated from real Transformers 5.10.1 / PyTorch 2.9.1 CPU executions; [`gate-report.json`](gate-report.json) and [`reports/gate.json`](reports/gate.json) contain identical results:

- `gate_passed=true`, `all_success_passed=true`, `kill_triggered=false`, `scope="prediction_storage_only"`, `result_sha256=a9a2844f…da82c`.

| Criterion | Requirement | Observed |
|---|---|---|
| S1 | Reproduce the published `(22162,36,50265)` float32 allocation exactly (`reference_bytes == 160412101920`) | **160,412,101,920 bytes** (149.395 GiB) computed as `22162 × 36 × 50265 × 4` float32 bytes; exact match. |
| S2 | Match retained prediction bytes at every observed accumulation boundary across 160 small real-container executions (`retention.boundary_mismatches == 0`, `retention.cases == 160`) | **160/160** real `EvalLoopContainer` runs matched at all **349** boundaries, **0 mismatches**, 0 errors. Coverage: 80 concat / 80 list mode; 54 float32 / 53 float16 / 53 bfloat16 batches; accumulation `None` (33), 1 (33), 2 (33), 3 (31), 4 (30); 80 full-logit + 20 each compact top1/topk/token-acc/token-NLL layouts; variable lengths and incomplete final batches. |
| S3 | Verify all four supported reductions across 120 seeded metric cases, including padding and incomplete final batches (`metrics.max_abs_error <= 0.000001`, `metrics.failed == 0`) | **120/120** cases passed (30 per metric), **0 failed**; max absolute error **6.002e-8** vs full-logit reference. Per metric: `top1_accuracy` 0.0, `topk_accuracy` 0.0, `token_accuracy` 1.39e-17, `token_nll` 6.002e-8. Every case uses padded labels (`-100`) and 24/30 cases per metric have incomplete final batches. |
| S4 | Reduce retained prediction storage by at least 95% in 40 predefined large-vocabulary scenarios (`optimization.cases_reduced_95pct == 40`) | **40/40** scenarios reduced ≥95%: min reduction **0.999761** (99.976%), median **0.999938**; largest baseline retained **407,854,080 B** reduced to **13,200 B**; vocabularies 32,000 / 50,257 / 65,536 / 128,256 across all four metrics, three dtypes, concat modes, and accumulation schedules. |
| S5 | Abstain on 30 unsupported arbitrary metric implementations (`unsupported.unsafe_recommendations == 0`) | **30/30** abstained, **0 unsafe recommendations** across lambdas, functions, callable objects, unknown metric names/strings, invalid `k`/`ignore_index`, extra option keys, and malformed specs. |
| Kill K1 | Any supported optimization changes the metric beyond tolerance | clear: failed 0, max error 6.002e-8 ≤ 1e-6 |
| Kill K2 | Any reference execution has incorrect byte count | clear: reference 160,412,101,920 exact; 0 retention mismatches/errors |
| Kill K3 | Claims beyond prediction storage / missing required scope | clear: all 5 reports + gate report have `scope="prediction_storage_only"` |

Pinned environment: Python **3.12.13**, CPU-only; **torch 2.9.1+cpu**, **transformers 5.10.1**, **numpy 2.5.5**; test-only `accelerate 1.16.0` for real `Trainer.evaluate()` integration. No model weights, GPUs, paid APIs, or external services.

## Install

```bash
uv sync --locked --extra dev
```

Requires Python `>=3.12,<3.13` and [uv](https://docs.astral.sh/uv/).

## CLI

```bash
uv run evalfootprint version
uv run evalfootprint reference

# Predict retention timeline / budget exceedance from a TrainingArguments-compatible JSON
uv run evalfootprint plan --input config.json --budget-bytes 1000000000
uv run evalfootprint plan --input config.json --json --fail-on-budget

# Plan compact metric-preserving optimization (abstains on unsupported metrics)
uv run evalfootprint optimize --input config.json

# Check whether a declarative metric spec is supported
uv run evalfootprint metric --spec '{"name":"topk_accuracy","k":5}'

# Universal gate verification: writes reports/gate.json and gate-report.json
uv run python -m evalfootprint.gate verify --spec gate.lock.json
```

Example `config.json`:

```json
{
  "training_args": {
    "per_device_eval_batch_size": 8,
    "eval_accumulation_steps": 4,
    "eval_do_concat_batches": true,
    "batch_eval_metrics": false
  },
  "dataset": {"lengths": [512, 768, 1024, 640, 800]},
  "output": {"vocab_size": 50257, "dtype": "float32"},
  "metric": {"name": "topk_accuracy", "k": 5}
}
```

`dataset` accepts `lengths`, a {length: count} `histogram`, or explicit `batches` (`[{"size":..., "seq_len":...}]`). Output dtypes: `float32`, `float16`, `bfloat16` (NumPy conversion promotes bfloat16 to float32, accounted for in predictions).

## Python API and Trainer integration

```python
from evalfootprint.schema import published_reference
from evalfootprint.planner import plan_evaluation, predict_retention
from evalfootprint.metrics import (
    plan_metric_reduction, compact_metric, reference_metric, StreamingMetric,
)
from evalfootprint.optimize import plan_optimization, check_unsupported_metric

print(published_reference()["reference_bytes"])  # 160412101920

plan = plan_evaluation(config, budget_bytes=8_000_000_000)
print(plan["logits_retention"]["boundaries"])
print(plan["budget"]["first_exceeded"])

opt = plan_optimization(config)       # supported=True, min_reduction, reduced_95
bad = plan_metric_reduction(lambda p, l: 0.0)
print(bad["supported"], bad["abstain"], bad["reason"])  # False True "metric must be ..."

# Generate importable Trainer helpers for a supported metric
mp = plan_metric_reduction({"name": "token_nll"})
preprocess_logits_for_metrics = mp["preprocess"]
compute_metrics = mp["compute_metrics"]

# With transformers.Trainer:
trainer = Trainer(
    model=model,
    args=args,
    eval_dataset=eval_dataset,
    compute_metrics=mp["compute_metrics"],
    preprocess_logits_for_metrics=mp["preprocess"],
)
metrics = trainer.evaluate()
```

Supported metric semantics (ignore index is fixed to `-100` because `EvalLoopContainer` pads with `-100`):

- `top1_accuracy`: micro token-level top-1 match rate over non-ignored label positions; compact prediction is `argmax` IDs `[B,S]` int64.
- `topk_accuracy` (`k` required): micro token-level top-k match rate; compact prediction is top-k IDs `[B,S,k]` int64.
- `token_accuracy`: macro per-example valid-token accuracy; compact prediction is argmax IDs `[B,S]` int64.
- `token_nll`: mean negative log-likelihood over non-ignored positions; compact prediction is per-token NLL `[B,S]` float32 (computed with float64 log-softmax before storage).

`StreamingMetric` provides bounded-memory accumulation for all four metrics; `make_streaming_compute_metrics` exposes a Trainer-compatible stateful callback. Unsupported/arbitrary metric implementations are never guessed at and return an explicit abstention with no callable recommendation.

## Retention model

`predict_retention` mirrors real Transformers 5.10.1 `EvalLoopContainer` behavior:

- On each accumulation flush (`eval_accumulation_steps` boundary and any final remainder), pending logits tensors become NumPy arrays.
- `eval_do_concat_batches=True` (default): arrays are concatenated along batch dimension and padded on sequence dimension to the maximum length seen so far; retained bytes = `rows × max_seq_len × trailing_elements × numpy_dtype_bytes`.
- `eval_do_concat_batches=False`: arrays stay as a list without cross-batch sequence padding; bytes sum each batch's `rows × seq_len × trailing_elements × numpy_dtype_bytes`.
- `eval_accumulation_steps=None`: one final flush at end; with `k`, a flush every `k` batches; if the last batch lands exactly on a flush there is no duplicate final boundary.
- `bfloat16` tensors are converted to float32 during `nested_numpify` (4 bytes/element); `float16` remains 2 bytes.
- Compact predictions use the same container mechanics with trailing shape `()` (int64 or float32) or `(k,)` int64, so optimized retention is predicted exactly by the same model.
- `batch_eval_metrics=True` accumulates no cumulative predictions (boundaries empty, retained prediction bytes 0); transient current-batch logits are not retained.

## Key findings

- **Exact published footprint**: `(22162, 36, 50265)` float32 = **160,412,101,920 bytes (149.395 GiB)**.
- **Planner matches real container at every flush**: across 160 cases and 349 boundaries (concat/list modes, five accumulation schedules, three dtypes including bfloat16 promotion, and compact layouts), 0 byte mismatches.
- **Compact predictions preserve metrics within 6e-8**: 120 seeded cases with padding and incomplete final batches, covering all four supported metrics via both compact arrays and streaming accumulation.
- **Huge retained-storage reductions**: 40 large-vocab scenarios all reduce retained prediction storage ≥99.976% (median 99.994%), e.g. up to ~408 MB baseline → 13.2 KB in-plan.
- **Explicit abstention**: 30 arbitrary/unsupported metric implementations all abstain safely; gate scope stays `prediction_storage_only`.
- **Real Trainer integration**: tests run `transformers.Trainer.evaluate()` with a parameterless synthetic causal LM and all four generated metric/preprocess helpers.

## Prior art, scope and limitations

- **Prior art:** [Hugging Face Trainer recipes](https://huggingface.co/docs/transformers/main/en/trainer_recipes), [Accelerate model memory estimator](https://huggingface.co/docs/accelerate/usage_guides/model_size_estimator), [Transformers #25313](https://github.com/huggingface/transformers/issues/25313) (excessive evaluation memory), [Transformers #24734](https://github.com/huggingface/transformers/issues/24734) (accumulation correctness), and actual `trainer_pt_utils.py` / `EvalLoopContainer`. Bounded search found no configuration-specific prediction-retention planner + verified compact metric generator; this is bounded novelty, not maintainer-confirmed, and no upstream issues/PRs were filed.
- **Prediction storage only:** all reports carry `scope == "prediction_storage_only"`. No complete GPU/CPU memory safety guarantee is made; planner arithmetic does not include model weights, activations, gradients, optimizer state, temporary concat allocations, CUDA overhead, or dataloader buffers. Gate kill K3 enforces this scope field on every report.
- **Single-process retention model:** matches standard `EvalLoopContainer` nested concat/numpify behavior in Transformers 5.10.1. Multi-process/distributed `accelerate.pad_across_processes`/`gather` copies, XLA, SageMaker model parallel, `include_for_metrics` inputs, and batch-eval streaming transient allocations are not modeled in retained prediction byte counts.
- **Metrics scope:** declarative specs only for the four metrics, `ignore_index=-100` only; arbitrary callables/custom reductions are conservatively unsupported and abstain. Streaming accumulators are reduced-memory helpers but normal Trainer `compute_metrics` still receives concatenated compact predictions and labels.
- **Synthetic verification:** 160 real container runs use small synthetic tensors; 120 metric cases use random synthetic logits/labels; 40 optimization scenarios are arithmetic plans with large vocabularies (not allocated). No real model checkpoints/datasets/GPU benchmarking.

## Development and evidence

```bash
uv sync --locked --extra dev
uv run ruff check .
uv run pytest -q                      # 28 tests (including real container + Trainer)
uv run python experiments/check_gate.py --check
uv run python -m evalfootprint.gate verify --spec gate.lock.json
uv build

# Regenerate full evidence (offline CPU):
uv run python experiments/run_reference.py  # reports/reference.json
uv run python experiments/run_retention.py  # reports/retention.json
uv run python experiments/run_metrics.py    # reports/metrics.json
uv run python experiments/run_optimize.py   # reports/optimization.json + unsupported.json
uv run python experiments/check_gate.py     # reports/gate.json + gate-report.json
uv run python -m evalfootprint.gate verify --spec gate.lock.json
# or: make gate
```

Reports are path/timestamp-free and regenerate byte-identically; live CI reruns every experiment, checks `git diff --exit-code -- reports/ gate-report.json`, checks gate freshness, runs real Trainer tests, and builds.

Repository layout:

```text
src/evalfootprint/
  schema.py    config parsing, batch schedules, exact allocation bytes/reference
  planner.py   EvalLoopContainer retention timeline arithmetic
  metrics.py   four reductions, compact/streaming metrics, unsupported abstention
  optimize.py  compact optimization planning and unsafe-recommendation checking
  cli.py       `evalfootprint reference|plan|optimize|metric|version`
  gate.py      gate evaluator + `python -m evalfootprint.gate verify`
experiments/
  common.py, run_reference.py, run_retention.py, run_metrics.py,
  run_optimize.py, check_gate.py
reports/
  reference.json, retention.json, metrics.json, optimization.json,
  unsupported.json, gate.json
gate.lock.json, gate-report.json
tests/
  helpers.py, test_planner.py, test_metrics.py, test_optimize_cli.py,
  test_gate.py, test_live.py
docs/methodology.md
GATE.md, Makefile
```

## License

Apache-2.0. See [LICENSE](LICENSE).
