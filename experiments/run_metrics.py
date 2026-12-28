#!/usr/bin/env python3
"""S3: verify all four supported metric reductions across 120 seeded cases."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers.trainer_pt_utils import EvalLoopContainer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from common import write_report  # noqa: E402

from evalfootprint.metrics import (  # noqa: E402
    StreamingMetric,
    compact_metric,
    plan_metric_reduction,
    reference_metric,
)

TOLERANCE = 1e-6
CASES_PER_METRIC = 30
METRICS = ["top1_accuracy", "topk_accuracy", "token_accuracy", "token_nll"]
VOCABS = [23, 37, 67, 101, 251]


def _report_float(value: float) -> float:
    """Round reporting-only floats so reports are byte-identical across CPUs.

    Low-order float64 differences (~1e-16) can occur in log-softmax reductions
    on different CPUs; 9 decimal places is far below the 1e-6 gate tolerance.
    """
    return round(float(value), 9)


def _spec_for(metric: str, case_idx: int) -> dict:
    if metric == "topk_accuracy":
        return {"name": "topk_accuracy", "k": 2 + (case_idx % 4)}
    return {"name": metric}


def main() -> int:
    rows: list[dict] = []
    failed = 0
    max_error = 0.0
    per_metric: dict[str, dict] = defaultdict(
        lambda: {"cases": 0, "failed": 0, "max_abs_error": 0.0}
    )

    for metric_idx, metric_name in enumerate(METRICS):
        for case_idx in range(CASES_PER_METRIC):
            spec = _spec_for(metric_name, case_idx)
            seed = 700_000 + metric_idx * 10_000 + case_idx * 37
            rng = np.random.default_rng(seed)
            batch_size = [2, 3, 4, 5][case_idx % 4]
            full_blocks = 2 + (case_idx % 4)
            if case_idx % 5 == 0:
                remainder = 0
            else:
                remainder = 1 + (case_idx % 3)
            n_examples = full_blocks * batch_size + remainder
            vocab = VOCABS[case_idx % len(VOCABS)]
            max_len = 4 + (case_idx % 7)
            lengths = [int(rng.integers(2, max_len + 1)) for _ in range(n_examples)]
            row: dict = {
                "id": f"met-{metric_idx}-{case_idx:02d}",
                "metric": metric_name,
                "spec": spec,
                "seed": seed,
                "batch_size": batch_size,
                "examples": n_examples,
                "num_batches": (n_examples + batch_size - 1) // batch_size,
                "max_seq_len": max(lengths),
                "vocab_size": vocab,
                "incomplete_final_batch": bool(n_examples % batch_size != 0),
                "label_padding_tokens": 0,
                "reference_value": None,
                "compact_value": None,
                "streaming_value": None,
                "compact_error": None,
                "streaming_error": None,
                "abs_error": None,
                "passed": False,
                "error": None,
            }
            try:
                raw_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
                padding_tokens = 0
                for start in range(0, n_examples, batch_size):
                    chunk = lengths[start : start + batch_size]
                    bsz = len(chunk)
                    seq = max(chunk)
                    logits_np = rng.normal(size=(bsz, seq, vocab)).astype(np.float32)
                    logits = torch.from_numpy(logits_np)
                    labels = torch.full((bsz, seq), -100, dtype=torch.long)
                    for r, length in enumerate(chunk):
                        tokens = rng.integers(0, vocab, size=length)
                        labels[r, :length] = torch.from_numpy(tokens).to(torch.long)
                        # First token always valid; randomly mask others (padding labels).
                        mask = rng.random(length) < 0.2
                        mask[0] = False
                        labels[r, :length][torch.from_numpy(mask)] = -100
                    padding_tokens += int((labels == -100).sum().item())
                    raw_batches.append((logits, labels))
                row["label_padding_tokens"] = padding_tokens

                # Independent full-logit reference, padded across batches to global max seq.
                global_seq = max(logits.shape[1] for logits, _ in raw_batches)
                full_logits = []
                full_labels = []
                for logits, labels in raw_batches:
                    seq = logits.shape[1]
                    if seq < global_seq:
                        pad_logits = torch.zeros(
                            (logits.shape[0], global_seq - seq, vocab), dtype=torch.float32
                        )
                        pad_labels = torch.full(
                            (labels.shape[0], global_seq - seq), -100, dtype=torch.long
                        )
                        logits = torch.cat([logits, pad_logits], dim=1)
                        labels = torch.cat([labels, pad_labels], dim=1)
                    full_logits.append(logits)
                    full_labels.append(labels)
                ref_value = reference_metric(
                    spec, torch.cat(full_logits, dim=0), torch.cat(full_labels, dim=0)
                )

                plan = plan_metric_reduction(spec)
                if not plan["supported"]:
                    raise RuntimeError(f"metric unexpectedly unsupported: {spec}")
                preprocess = plan["preprocess"]
                compute_metrics = plan["compute_metrics"]
                preds_container = EvalLoopContainer(do_nested_concat=True, padding_index=-100)
                labels_container = EvalLoopContainer(do_nested_concat=True, padding_index=-100)
                streaming = StreamingMetric(spec)
                for logits, labels in raw_batches:
                    compact_pred = preprocess(logits, labels)
                    preds_container.add(compact_pred)
                    labels_container.add(labels)
                    streaming.update(compact_pred.detach().cpu().numpy(), labels.numpy())
                pred_arrays = preds_container.get_arrays()
                label_arrays = labels_container.get_arrays()

                class _EvalPred:
                    predictions = pred_arrays
                    label_ids = label_arrays

                metrics_dict = compute_metrics(_EvalPred())
                compact_value = float(metrics_dict[metric_name])
                compact_check = compact_metric(spec, pred_arrays, label_arrays)
                if abs(compact_check - compact_value) > 1e-12:
                    raise RuntimeError("compute_metrics disagrees with compact_metric")
                stream_value = float(streaming.compute())
                compact_error = _report_float(abs(compact_value - ref_value))
                streaming_error = _report_float(abs(stream_value - ref_value))
                abs_error = _report_float(max(compact_error, streaming_error))
                passed = bool(abs_error <= TOLERANCE)
                row.update(
                    {
                        "reference_value": _report_float(ref_value),
                        "compact_value": _report_float(compact_value),
                        "streaming_value": _report_float(stream_value),
                        "compact_error": compact_error,
                        "streaming_error": streaming_error,
                        "abs_error": abs_error,
                        "passed": passed,
                    }
                )
                if not passed:
                    failed += 1
                max_error = max(max_error, float(abs_error))
                per_metric[metric_name]["cases"] += 1
                per_metric[metric_name]["failed"] += 0 if passed else 1
                per_metric[metric_name]["max_abs_error"] = max(
                    float(per_metric[metric_name]["max_abs_error"]), float(abs_error)
                )
            except Exception as exc:  # noqa: BLE001
                failed += 1
                row["error"] = f"{type(exc).__name__}: {str(exc)[:280]}"
                per_metric[metric_name]["cases"] += 1
                per_metric[metric_name]["failed"] += 1
            rows.append(row)

    report = {
        "criterion": "S3",
        "description": (
            "verify four supported reductions (top1_accuracy, topk_accuracy, "
            "token_accuracy, token_nll) across 120 seeded metric cases including "
            "padding and incomplete final batches"
        ),
        "threshold": {"cases": 120, "max_abs_error": TOLERANCE, "failed": 0},
        "metrics": {
            "cases": len(rows),
            "failed": failed,
            "max_abs_error": max_error,
            "tolerance": TOLERANCE,
            "per_metric": dict(sorted(per_metric.items())),
        },
        "rows": rows,
    }
    path = write_report("metrics.json", report)
    print(
        json.dumps(report["metrics"], sort_keys=True) + f"\nwrote {path}"
    )
    return 0 if len(rows) == 120 and failed == 0 and max_error <= TOLERANCE else 1


if __name__ == "__main__":
    raise SystemExit(main())
