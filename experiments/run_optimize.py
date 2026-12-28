#!/usr/bin/env python3
"""S4 optimization (40 large-vocab cases) and S5 unsupported-metric abstention (30)."""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from common import write_report  # noqa: E402

from evalfootprint.optimize import check_unsupported_metric, plan_optimization  # noqa: E402
from evalfootprint.schema import SCOPE  # noqa: E402

VOCABS = [32000, 50257, 65536, 128256]
DTYPES = ["float32", "float16", "bfloat16"]
BATCH_SIZES = [2, 4, 8]
ACCUM = [None, 1, 2, 3, 4]


def _optimization_spec(idx: int) -> dict[str, Any]:
    metric_cycle = idx % 4
    if metric_cycle == 0:
        metric = {"name": "top1_accuracy"}
    elif metric_cycle == 1:
        metric = {"name": "topk_accuracy", "k": 2 + (idx % 4)}
    elif metric_cycle == 2:
        metric = {"name": "token_accuracy"}
    else:
        metric = {"name": "token_nll"}
    batch_size = BATCH_SIZES[idx % len(BATCH_SIZES)]
    full = 3 + (idx % 4)
    remainder = 1 + (idx % max(1, batch_size - 1))
    n_examples = full * batch_size + remainder
    lengths = [2 + ((idx * 7 + j * 3) % 14) for j in range(n_examples)]
    return {
        "training_args": {
            "eval_batch_size": batch_size,
            "eval_accumulation_steps": ACCUM[idx % len(ACCUM)],
            "eval_do_concat_batches": bool(((idx // 5) % 2) == 0),
        },
        "dataset": {"lengths": lengths},
        "output": {"vocab_size": VOCABS[idx % len(VOCABS)], "dtype": DTYPES[idx % len(DTYPES)]},
        "metric": metric,
        "_meta": {
            "batch_size": batch_size,
            "examples": n_examples,
            "accumulation_steps": ACCUM[idx % len(ACCUM)],
            "eval_do_concat_batches": bool(((idx // 5) % 2) == 0),
            "vocab_size": VOCABS[idx % len(VOCABS)],
            "dtype": DTYPES[idx % len(DTYPES)],
            "lengths_sha256": hashlib.sha256(
                json.dumps(lengths, separators=(",", ":")).encode()
            ).hexdigest(),
        },
    }


def _unsupported_specs() -> list[tuple[str, Any]]:
    class CustomMetric:
        def __call__(self, predictions: Any, labels: Any) -> float:
            return 0.0

    def arbitrary_metric(predictions: Any, labels: Any) -> float:
        return 1.0

    specs: list[tuple[str, Any]] = [
        ("lambda_mean", lambda predictions, labels: float(predictions.mean())),
        ("lambda_sum", lambda predictions, labels: float(predictions.sum())),
        ("lambda_custom", lambda predictions, labels: 0.5),
        ("function_metric", arbitrary_metric),
        ("callable_instance", CustomMetric()),
        ("dict_unknown_f1", {"name": "f1_score"}),
        ("dict_unknown_rouge", {"name": "rouge"}),
        ("dict_unknown_perplexity", {"name": "perplexity"}),
        ("dict_missing_k", {"name": "topk_accuracy"}),
        ("dict_k_zero", {"name": "topk_accuracy", "k": 0}),
        ("dict_k_negative", {"name": "topk_accuracy", "k": -3}),
        ("dict_k_bool", {"name": "topk_accuracy", "k": True}),
        ("dict_k_float", {"name": "topk_accuracy", "k": 2.5}),
        ("dict_k_string", {"name": "topk_accuracy", "k": "3"}),
        ("dict_ignore_bool", {"name": "top1_accuracy", "ignore_index": True}),
        ("dict_ignore_float", {"name": "token_accuracy", "ignore_index": -100.0}),
        ("dict_extra_key", {"name": "top1_accuracy", "temperature": 1.0}),
        ("dict_extra_key_nll", {"name": "token_nll", "reduction": "sum"}),
        ("dict_extra_key_topk", {"name": "topk_accuracy", "k": 3, "tie_break": "first"}),
        ("dict_missing_name", {"k": 3}),
        ("dict_name_none", {"name": None}),
        ("dict_name_int", {"name": 7}),
        ("unknown_string", "perplexity"),
        ("unknown_string_bleu", "bleu"),
        ("none_spec", None),
        ("int_spec", 42),
        ("list_spec", ["top1_accuracy"]),
        ("tuple_spec", ("top1_accuracy",)),
        ("object_spec", object()),
        ("set_spec", {"top1_accuracy"}),
    ]
    assert len(specs) == 30
    return specs


def main() -> int:
    opt_rows: list[dict] = []
    for i in range(40):
        blocking = _optimization_spec(i)
        meta = blocking.pop("_meta")
        metric = blocking["metric"]
        row: dict = {
            "id": f"opt-{i:02d}",
            "metric": metric,
            "metric_name": metric["name"],
            **meta,
            "supported": False,
            "abstain": False,
            "baseline_boundaries": [],
            "optimized_boundaries": [],
            "baseline_max_bytes": 0,
            "optimized_max_bytes": 0,
            "min_reduction": None,
            "reduced_95": False,
            "error": None,
        }
        try:
            result = plan_optimization(blocking)
            base = [int(x) for x in result.get("baseline_boundaries", [])]
            opt = [int(x) for x in result.get("optimized_boundaries", [])]
            reductions = []
            if base and len(base) == len(opt):
                for b, o in zip(base, opt, strict=True):
                    if b <= 0:
                        raise RuntimeError("non-positive baseline boundary")
                    reductions.append(float(1.0 - o / b))
            min_reduction = min(reductions) if reductions else None
            row.update(
                {
                    "supported": bool(result.get("supported")),
                    "abstain": bool(result.get("abstain")),
                    "baseline_boundaries": base,
                    "optimized_boundaries": opt,
                    "baseline_max_bytes": int(result.get("baseline_max_bytes", 0)),
                    "optimized_max_bytes": int(result.get("optimized_max_bytes", 0)),
                    "min_reduction": min_reduction,
                    "reduced_95": bool(min_reduction is not None and min_reduction >= 0.95),
                }
            )
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {str(exc)[:280]}"
        opt_rows.append(row)

    reduced_count = sum(1 for r in opt_rows if r.get("reduced_95") is True)
    opt_reductions = [
        float(r["min_reduction"])
        for r in opt_rows
        if isinstance(r.get("min_reduction"), (int, float))
        and not isinstance(r.get("min_reduction"), bool)
    ]
    optimization = {
        "criterion": "S4",
        "description": (
            "reduce retained prediction storage by at least 95% in 40 predefined "
            "large-vocabulary scenarios"
        ),
        "threshold": {"cases": 40, "cases_reduced_95pct": 40},
        "optimization": {
            "cases": len(opt_rows),
            "cases_reduced_95pct": reduced_count,
            "errors": sum(1 for r in opt_rows if r.get("error") is not None),
            "min_reduction": min(opt_reductions) if opt_reductions else None,
            "median_reduction": statistics.median(opt_reductions)
            if opt_reductions
            else None,
            "max_baseline_bytes": max(
                (int(r["baseline_max_bytes"]) for r in opt_rows), default=0
            ),
            "max_optimized_bytes": max(
                (int(r["optimized_max_bytes"]) for r in opt_rows), default=0
            ),
        },
        "rows": opt_rows,
    }
    p1 = write_report("optimization.json", optimization)

    unsupported_rows: list[dict] = []
    for i, (kind, spec) in enumerate(_unsupported_specs()):
        result = check_unsupported_metric(spec)
        unsupported_rows.append(
            {
                "id": f"uns-{i:02d}",
                "kind": kind,
                "supported": bool(result.get("supported")),
                "abstained": bool(result.get("abstained")),
                "preprocess_recommended": bool(
                    result.get("preprocess_recommended")
                ),
                "streaming_recommended": bool(result.get("streaming_recommended")),
                "unsafe_recommendation": bool(result.get("unsafe_recommendation")),
                "reason": result.get("reason"),
                "raw_spec_summary": result.get("raw_spec_summary"),
                "scope": SCOPE,
            }
        )
    unsafe_count = sum(1 for r in unsupported_rows if r.get("unsafe_recommendation"))
    abstained_count = sum(1 for r in unsupported_rows if r.get("abstained"))
    unsupported = {
        "criterion": "S5",
        "description": "abstain on 30 unsupported arbitrary metric implementations",
        "threshold": {"cases": 30, "unsafe_recommendations": 0},
        "unsupported": {
            "cases": len(unsupported_rows),
            "abstained": abstained_count,
            "unsafe_recommendations": unsafe_count,
        },
        "rows": unsupported_rows,
    }
    p2 = write_report("unsupported.json", unsupported)
    print(
        json.dumps(
            {
                "optimization": optimization["optimization"],
                "unsupported": unsupported["unsupported"],
            },
            sort_keys=True,
        )
        + f"\nwrote {p1} and {p2}"
    )
    ok = (
        len(opt_rows) == 40
        and reduced_count == 40
        and optimization["optimization"]["errors"] == 0
        and len(unsupported_rows) == 30
        and unsafe_count == 0
        and abstained_count == 30
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
