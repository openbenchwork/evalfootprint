# AGENTS.md — evalfootprint

## Project

Predict Hugging Face Trainer evaluation retained prediction storage across
EvalLoopContainer accumulation boundaries, reproduce the published (22162,36,50265)
float32 allocation, verify four metric-preserving compact reductions, and abstain
on unsupported metrics. Public repo `openbenchwork/evalfootprint` (Apache-2.0),
Python 3.12.13, torch 2.9.1+cpu / transformers 5.10.1 / numpy 2.5.5.

## Rules

- Work only in this repo. CPU-only, synthetic tensors/data; no model weights,
  GPUs, paid APIs, secrets, or public listeners.
- Pre-registered gate is `GATE.md` (copied from batch-11-codex #1); thresholds
  and scope are locked in `gate.lock.json`. Never weaken criteria; reports must
  come from real scripts; `experiments/check_gate.py` and
  `python -m evalfootprint.gate verify --spec gate.lock.json` recompute from rows
  and fail closed.
- Every report MUST carry `scope == "prediction_storage_only"` and must never
  claim total GPU/CPU memory safety from prediction-storage estimates.
- Keep reports path/timestamp-free and deterministic (CI regenerates and diffs
  `reports/` + `gate-report.json`). Real Trainer integration requires accelerate
  only in dev extra; keep runtime deps torch CPU / transformers 5.10.1 / numpy.
- Unsupported arbitrary metric callables/specs must abstain with no callable
  recommendations. `ignore_index` is restricted to -100 (container padding).
- Retained prediction bytes exclude temporary concat peaks and non-prediction
  tensors; document scope clearly.

## Commands

```bash
uv sync --locked --extra dev
uv run ruff check .
uv run pytest -q                          # 28 tests incl. real container + Trainer
make gate                                 # regenerate evidence + gate + verify
uv run python experiments/check_gate.py --check
uv run python -m evalfootprint.gate verify --spec gate.lock.json
uv build
```

## Snapshot

S1 reference 160,412,101,920 bytes (149.395 GiB) exact. S2 160/160 real-container
cases, 349 boundaries, 0 mismatches. S3 120/120 metric cases (30 per metric),
max abs error 6.002e-8, 0 failed. S4 40/40 large-vocab cases reduced >=95%
(min reduction 0.999761, median 0.999938; max baseline 407,854,080 B -> 13,200 B).
S5 30/30 unsupported metrics abstained, 0 unsafe. K1–K3 clear; scope
prediction_storage_only. CI main/tag run IDs tracked in workspace ledger after
release.
