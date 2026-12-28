# EvalFootprint — Pre-registered Gate

Copied verbatim from `/home/moy/workspaces/proposals/batch-11-codex.md`
(section `# 1. EvalFootprint`) before implementation. Thresholds are not weakened.

# 1. EvalFootprint

**Predict exactly how much prediction data Hugging Face Trainer will retain during evaluation, then generate a smaller metric-preserving evaluation configuration.**

**AI/ML-related:** Yes — LLM fine-tuning and evaluation infrastructure.

### Problem and impact

A model can train successfully for hours and then exhaust GPU or host memory during its first evaluation. The culprit can be accumulated predictions of shape `[examples, sequence_length, vocabulary_size]`.

A particularly compelling [Hugging Face support report](https://discuss.huggingface.co/t/cuda-out-of-memory-when-using-trainer-with-compute-metrics/2941) documents an attempted allocation of **149 GiB** for evaluation predictions.

Moving accumulated predictions to CPU can simply transfer the failure to host memory.

The beneficiaries include Transformers and TRL users, fine-tuning recipe maintainers, university compute clusters and teams paying for distributed training. A successful project could catch this failure before launching the job and supply an immediately usable correction.

### Closest prior art and gap

- [Hugging Face Trainer recipes](https://huggingface.co/docs/transformers/main/en/trainer_recipes) explain evaluation memory pressure and mitigation options.
- [Accelerate model memory estimator](https://huggingface.co/docs/accelerate/usage_guides/model_size_estimator) estimates model-related memory requirements.
- [Transformers issue #25313](https://github.com/huggingface/transformers/issues/25313) reports excessive evaluation memory consumption.
- [Transformers issue #24734](https://github.com/huggingface/transformers/issues/24734) demonstrates why changing accumulation behaviour deserves correctness testing.
- [Actual Trainer evaluation containers](https://github.com/huggingface/transformers/blob/main/src/transformers/trainer_pt_utils.py) provide executable reference behaviour.

The gap is a **configuration-specific prediction-retention planner** that accounts for concatenation, variable-length padding, accumulation boundaries, dtype conversion and metric requirements, then verifies the proposed optimization against real evaluation machinery.

It is distinct from `batchverdict`. The primary output is memory planning and a reduction strategy for retained predictions.

### Four-week MVP

Deliver a Python package and CLI accepting:

- TrainingArguments-compatible JSON.
- Dataset length or sequence-length histogram.
- Output tensor descriptions, vocabulary size and dtype.
- A supported metric specification.

Produce host/device prediction-storage timelines, the batch at which a budget is exceeded, and importable `preprocess_logits_for_metrics` or streaming metric implementations.

Initially support top-1 accuracy, top-k accuracy, token accuracy and token-level negative log-likelihood.

Use Transformers 5.10.1, `EvalLoopContainer`, CPU PyTorch and deterministic synthetic logits. Exercise Trainer through a parameterless synthetic output producer.

**Machine fit.** Large scenarios use integer shape arithmetic. Small executions measure real tensor and NumPy storage. The agent can process independent evaluation schedules incrementally in low-priority workers.

### Pre-registered release gate

| Success criterion | Automated verification |
|---|---|
| Reproduce the published `(22162,36,50265)` float32 allocation exactly | `gate-report.json.reference_bytes == 160412101920` |
| Match retained prediction bytes at every observed accumulation boundary across 160 small real-container executions | `retention.boundary_mismatches == 0` and `retention.cases == 160` |
| Verify all four supported reductions across 120 seeded metric cases, including padding and incomplete final batches | `metrics.max_abs_error <= 0.000001` and `metrics.failed == 0` |
| Reduce retained prediction storage by at least 95% in 40 predefined large-vocabulary scenarios | `optimization.cases_reduced_95pct == 40` |
| Abstain on 30 unsupported arbitrary metric implementations | `unsupported.unsafe_recommendations == 0` |

**Kill criteria.** Kill if any supported optimization changes the metric beyond tolerance, any reference execution has an incorrect byte count, or the tool reports a complete GPU-memory safety guarantee from prediction-storage estimates alone.

The last condition is checked by asserting `scope == "prediction_storage_only"` on every report.

### Distribution and publication

Publish on PyPI with examples for Transformers Trainer and TRL recipes. A GitHub Action could annotate training-configuration changes with projected evaluation memory.

**Publication potential:** Strong systems-engineering article or reproducibility workshop paper on evaluation memory amplification.

**Novelty confidence: Medium-high.** The mitigation techniques are established. Discovery of an existing tool that predicts actual Trainer retention schedules and generates verified metric-specific reductions would invalidate the differentiation.
