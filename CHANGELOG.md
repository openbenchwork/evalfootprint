# Changelog

## [0.1.0] - 2026-12-28

Initial public release.

### Added

- Exact allocation byte calculator and published `(22162,36,50265)` float32
  reference (`149.395 GiB` / `160,412,101,920` bytes).
- `predict_retention` / `plan_evaluation`: EvalLoopContainer-accurate retained
  prediction timeline arithmetic covering concat/list modes, accumulation
  schedules, float32/float16/bfloat16 NumPy conversion, compact layouts, and
  batch_eval_metrics no-cumulative mode; budget exceedance reporting.
- Four supported declarative metric reductions (`top1_accuracy`,
  `topk_accuracy`, `token_accuracy`, `token_nll`) with generated
  `preprocess_logits_for_metrics`, compact compute_metrics, bounded-memory
  `StreamingMetric`, and full-logit reference/metric comparison helpers.
- Conservative optimization planner and `check_unsupported_metric` abstention for
  arbitrary/unsupported metric implementations.
- CLI `evalfootprint reference|plan|optimize|metric|version`; universal
  `python -m evalfootprint.gate verify --spec gate.lock.json` and
  `gate.lock.json`; reports and root `gate-report.json` with mandatory
  `scope="prediction_storage_only"`.
- Pre-registered gate evidence: S1 exact reference bytes; S2 160/160 real
  container cases, 349 boundaries, 0 mismatches; S3 120/120 metric cases, max
  absolute error 6.002e-8, 0 failed; S4 40/40 large-vocab scenarios reduced
  ≥95% (min 0.999761, median 0.999938); S5 30/30 unsupported metrics abstained,
  0 unsafe; K1–K3 clear.
- 28 tests including real EvalLoopContainer and real parameterless
  `Trainer.evaluate()` integration across all four metrics; docs, Makefile, CI
  with deterministic evidence regeneration and report diff verification.
