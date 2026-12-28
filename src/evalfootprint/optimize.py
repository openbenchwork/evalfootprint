"""Metric-preserving optimization planning and conservative unsupported-metric abstention."""

from __future__ import annotations

from typing import Any

from .metrics import metric_layout, plan_metric_reduction
from .planner import predict_retention
from .schema import (
    SCOPE,
    SCOPE_NOTE,
    parse_plan_config,
    total_examples,
)


def plan_optimization(config: dict[str, Any]) -> dict[str, Any]:
    """Compare full-logit retention against compact metric-preserving preprocess."""
    parsed = parse_plan_config(config)
    metric_spec = parsed.get("metric")
    if metric_spec is None:
        return {
            "scope": SCOPE,
            "scope_note": SCOPE_NOTE,
            "supported": False,
            "abstain": True,
            "reason": "config.metric is required for optimization planning",
            "baseline_boundaries": [],
            "optimized_boundaries": [],
            "min_reduction": None,
            "reduced_95": False,
        }
    metric_plan = plan_metric_reduction(metric_spec)
    if not metric_plan["supported"]:
        return {
            "scope": SCOPE,
            "scope_note": SCOPE_NOTE,
            "supported": False,
            "abstain": True,
            "reason": metric_plan["reason"],
            "baseline_boundaries": [],
            "optimized_boundaries": [],
            "min_reduction": None,
            "reduced_95": False,
        }
    args = parsed["training_args"]
    batches = parsed["batches"]
    baseline = predict_retention(
        batches,
        vocab_size=parsed["vocab_size"],
        dtype=parsed["dtype"],
        accumulation_steps=args["eval_accumulation_steps"],
        do_concat_batches=args["eval_do_concat_batches"],
        batch_eval_metrics=args["batch_eval_metrics"],
    )
    layout = metric_layout(metric_plan["spec"])
    optimized = predict_retention(
        batches,
        vocab_size=parsed["vocab_size"],
        dtype=parsed["dtype"],
        accumulation_steps=args["eval_accumulation_steps"],
        do_concat_batches=args["eval_do_concat_batches"],
        batch_eval_metrics=args["batch_eval_metrics"],
        compact_layout=layout,
        layout_name=f"compact[{metric_plan['spec']['name']}]",
    )
    base_bytes = [int(b["retained_bytes"]) for b in baseline["boundaries"]]
    opt_bytes = [int(b["retained_bytes"]) for b in optimized["boundaries"]]
    reductions: list[float] = []
    if base_bytes and len(base_bytes) == len(opt_bytes):
        for base, opt in zip(base_bytes, opt_bytes, strict=True):
            if base > 0:
                reductions.append(float(1.0 - opt / base))
    min_reduction = min(reductions) if reductions else None
    return {
        "scope": SCOPE,
        "scope_note": SCOPE_NOTE,
        "supported": True,
        "abstain": False,
        "reason": None,
        "metric": metric_plan["spec"],
        "layout": layout,
        "vocab_size": parsed["vocab_size"],
        "dtype": parsed["dtype"],
        "examples": total_examples(batches),
        "batches": len(batches),
        "training_args": args,
        "baseline_boundaries": base_bytes,
        "optimized_boundaries": opt_bytes,
        "baseline_max_bytes": int(baseline["max_retained_bytes"]),
        "optimized_max_bytes": int(optimized["max_retained_bytes"]),
        "min_reduction": min_reduction,
        "reduced_95": bool(min_reduction is not None and min_reduction >= 0.95),
        "baseline_mode": baseline["mode"],
        "optimized_mode": optimized["mode"],
    }


def check_unsupported_metric(spec: Any) -> dict[str, Any]:
    """Return a conservative abstention record for arbitrary/unsupported metrics."""
    plan = plan_metric_reduction(spec)
    unsafe = bool(
        plan.get("supported") is True
        or plan.get("abstain") is not True
        or plan.get("preprocess") is not None
        or plan.get("compute_metrics") is not None
        or plan.get("streaming_compute_metrics") is not None
    )
    return {
        "scope": SCOPE,
        "scope_note": SCOPE_NOTE,
        "supported": bool(plan.get("supported")),
        "abstained": bool(plan.get("abstain")),
        "preprocess_recommended": bool(plan.get("preprocess") is not None),
        "streaming_recommended": bool(
            plan.get("streaming_compute_metrics") is not None
        ),
        "unsafe_recommendation": unsafe,
        "reason": plan.get("reason"),
        "raw_spec_summary": plan.get("raw_spec"),
    }


__all__ = ["check_unsupported_metric", "plan_optimization"]
