# Methodology

## Question

How much prediction storage will a Hugging Face `Trainer` evaluation retain across accumulation boundaries for a given configuration, which compact prediction reductions preserve supported metrics, and when must an optimization planner abstain?

`GATE.md` was copied verbatim from `proposals/batch-11-codex.md` §1 EvalFootprint before implementation; `gate.lock.json` locks the counts, thresholds, seeds, and scope. Every emitted report has `scope == "prediction_storage_only"`.

## Pinned environment

- Python 3.12.13, CPU-only, no model weights/GPU/paid APIs.
- Runtime/test: `torch 2.9.1+cpu` from PyTorch CPU index, `transformers 5.10.1`, `numpy 2.5.5`; `accelerate 1.16.0` only in dev extra so tests can run real `Trainer.evaluate()`.
- Real paths: `transformers.trainer_pt_utils.EvalLoopContainer`, `nested_concat`/`nested_numpify`, `torch` tensors and tensors→NumPy conversion, `transformers.Trainer`, and `xgboost`-free metric math. No model training or inference servers.

## Reference allocation (S1)

`published_reference()` computes `22162 × 36 × 50265 × 4 = 160,412,101,920` bytes (149.395 GiB) for the published float32 logits shape from the Hugging Face forum support report. The gate checker recomputes from shape/dtype and requires both computed and reported bytes equal 160,412,101,920.

## Retention planner (S2)

`predict_retention` models real `EvalLoopContainer(do_nested_concat=args.eval_do_concat_batches, padding_index=-100)` over batch specs `(size, seq_len)` produced from dataset lengths/histogram or explicit batches.

For each batch the Trainer adds logits tensor shape `(size, seq_len, *trailing)` to `all_preds`:

- **do_nested_concat=True** (default): `add` concatenates along dim 0 and pads dim 1 to the maximum sequence length seen so far. At each flush Trainer calls `to_cpu_and_numpy()`: pending tensors are converted to NumPy (`nested_numpify`) and concatenated with prior arrays (padding dim 1). Retained bytes after a flush are `total_examples_so_far × max_seq_len_so_far × trailing_elements × numpy_itemsize`. Flushes occur after each `eval_accumulation_steps` batch and for any final remainder; if the last batch lands on an exact accumulation boundary there is no extra final flush.
- **do_nested_concat=False**: `add` appends each tensor to a list; `to_cpu_and_numpy` converts each pending tensor to its own NumPy array and extends prior arrays without cross-batch padding. Retained bytes sum `batch_examples × batch_seq_len × trailing_elements × numpy_itemsize` across all batches converted so far.
- **eval_accumulation_steps=None**: one final flush (`get_arrays()`); otherwise every k-th batch plus residual.
- **dtype byte conversion**: float32 → 4 B, float16 → 2 B; bfloat16 tensor is 2 B but `nested_numpify` converts bfloat16 to float32, so retained NumPy arrays use 4 B/element.
- **Compact layouts**: same container mechanics with trailing `()` int64 (8 B), `(k,)` int64 (8k B), or `()` float32 (4 B) instead of `(vocab_size,)`.
- **batch_eval_metrics=True**: Trainer does not add predictions to `all_preds`; cumulative retained prediction bytes are 0 (empty boundary list). Transient current-batch logits are outside retained-storage accounting.

`experiments/run_retention.py` executes 160 seeded cases using real torch tensors and real `EvalLoopContainer`: 5 batch sizes, 2–6 full blocks plus varied remainders (complete and incomplete final batches), constant and varying sequence lengths, dtypes float32/float16/bfloat16, accumulation None/1/2/3/4, concat true/false, vocab 17–257, layouts 80 full logits + 20 each compact top1/topk/nll/token-accuracy. For every case it records actual `element_size()*numel()/nbytes` after each real flush (`tensors` + `arrays`), compares to planner boundaries, and sums mismatches. Gate recomputes mismatch count from predicted/observed boundary lists themselves.

## Supported metric reductions (S3)

Declarative specs only:

- `top1_accuracy`: micro token-level top-1 accuracy over labels != `-100`; preprocess returns `argmax` IDs `[B,S]` int64; compact metric compares flattened valid tokens.
- `topk_accuracy` (`k` positive integer): micro token-level top-k accuracy; preprocess returns top-k indices `[B,S,k]` int64; compact metric checks whether label appears in top-k per valid position.
- `token_accuracy`: macro average of per-example valid-token accuracies; preprocess returns argmax IDs `[B,S]` int64; compact metric reshapes batch/sequence rows and averages row accuracies over rows with valid labels.
- `token_nll`: mean negative log-likelihood over non-ignored positions; preprocess computes float64 `log_softmax`, gathers target label, negates, masks ignored positions to 0, casts per-token NLL to float32; compact metric averages valid entries. Reference computes mean NLL directly from full logits in float64.

`ignore_index` is restricted to `-100` because `EvalLoopContainer` pads from `nested_concat` with `-100`. All other metric names/keys, arbitrary callables, classes, non-dict/list/str objects are unsupported.

`experiments/run_metrics.py` runs 4 metrics × 30 seeded cases = 120: random vocabularies 23–251, batch sizes 2–5, variable per-batch lengths, incomplete final batches on most cases, random logits float32, labels with random `-100` masking, first token always valid. It builds an independent full-logit, globally sequence-padded reference and runs the generated preprocess through real `EvalLoopContainer` containers for predictions and labels (padding `-100`) plus `StreamingMetric` batch by batch. Generated `compute_metrics` is called on a simple EvalPrediction-like object and checked against `compact_metric`; compact and streaming values are compared to the full reference with tolerance 1e-6. Gate recomputes cases, failed count, max error, and verifies all four supported metric names are covered.

## Optimization and abstention (S4/S5)

`plan_optimization(config)` parses config, checks metric support, runs full-logit planner vs compact-layout planner, and computes per-boundary reduction `1 - optimized/baseline`; `min_reduction` is the minimum across boundaries and `reduced_95` requires ≥0.95 at every boundary.

`experiments/run_optimize.py` builds 40 predefined large-vocabulary scenarios: vocab ∈ {32000, 50257, 65536, 128256}, all four metrics (top-k k=2..5), dtypes float32/float16/bfloat16, batch sizes 2/4/8, accumulation None/1/2/3/4, concat true/false, deterministic incomplete final batches and varying lengths. It stores baseline and optimized boundary byte lists; gate recomputes reductions/min from boundary lists and counts cases with min reduction ≥0.95.

Thirty unsupported metric implementations include lambdas, named function, callable instance, unknown names/strings, missing/invalid `k`, invalid/extra option keys, wrong types (None/int/list/tuple/set/object), and malformed dicts. `plan_metric_reduction` returns `supported=False`, `abstain=True`, and `None` for preprocess/compute/streaming callables. `check_unsupported_metric` marks an unsafe recommendation if supported is true, abstain is not true, or any callable recommendation exists. Gate recomputes unsafe count from row flags.

## Gate evaluation and scope

`evalfootprint.gate.evaluate_reports` recomputes all criterion observations from report rows (reference formula, boundary list comparison, metric errors and coverage, optimization reduction math, unsupported flags), evaluates kills:

- K1: metric failed != 0 or max error > 1e-6 (or metrics missing);
- K2: reference bytes inconsistent or retention mismatch/errors (or missing);
- K3: any evidence report missing or `scope != "prediction_storage_only"`.

It emits `scope`, `scope_note`, criteria, kills, flags, and a canonical `result_sha256` over criteria/kill outcomes/observed; `render_gate` adds evidence SHA-256s. Missing/tampered reports fail closed. `experiments/check_gate.py` writes `reports/gate.json` and root `gate-report.json`; `--check` enforces both freshness and passing. `python -m evalfootprint.gate verify --spec gate.lock.json` validates the lockfile thresholds/scope and regenerates both reports, serving as the universal acceptance command.

## Tests and real Trainer integration

- 28 tests: planner/schema arithmetic and config parsing, compact/streaming/reference metric semantics, optimization/abstention/CLI, gate freshness/tamper/missing/lock checks, plus live tests.
- Live container test compares planner vs real `EvalLoopContainer` across concat/list, accumulation, dtypes, and compact layouts.
- Live Trainer test constructs a **parameterless** `PreTrainedModel` synthetic causal LM and real `Trainer.evaluate()` with `EvalLoopContainer`, all four supported metric specs, `preprocess_logits_for_metrics`, `compute_metrics`, CPU TrainingArguments, and small synthetic dataset; verifies metrics are finite, NLL positive, accuracies in [0,1].
- CI reruns all experiments, gate verification, tests, and `git diff --exit-code -- reports/ gate-report.json`.

## Limitations

- Scope is retained prediction storage only, not total GPU/CPU memory safety; temporary concat allocations during `nested_concat` and all non-prediction tensors are outside scope.
- Single-process model only; distributed gather/pad, XLA, SageMaker MP, `include_for_metrics` buffers, and batch-eval transient peak are not modeled in retained prediction byte counts.
- Supported metrics are the four declarative specs with `ignore_index=-100`; arbitrary custom metric callables or other ignore indices abstain.
- Large optimization scenarios are arithmetic plans, not allocated tensors; real container executions are small synthetic shapes. No model training or GPU measurement is performed.
