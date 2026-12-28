"""Command-line interface for EvalFootprint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .metrics import plan_metric_reduction
from .optimize import plan_optimization
from .planner import plan_evaluation
from .schema import SCOPE, SCOPE_NOTE, ConfigError, format_bytes, published_reference


def _load_json(path: str) -> dict:
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"input file not found: {path}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"invalid JSON input: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError("input JSON must be an object")
    return data


def _cmd_version(_args: argparse.Namespace) -> int:
    print(__version__)
    return 0


def _cmd_reference(_args: argparse.Namespace) -> int:
    print(json.dumps(published_reference(), indent=2, sort_keys=True))
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    try:
        config = _load_json(args.input)
        budget = args.budget_bytes
        plan = plan_evaluation(config, budget_bytes=budget)
    except ConfigError as exc:
        print(f"evalfootprint plan: error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(plan, indent=2, sort_keys=True, default=str))
    else:
        retention = plan["logits_retention"]
        print(f"scope: {SCOPE}")
        print(f"examples: {plan['examples']} batches: {plan['batches']}")
        print(
            f"full-logits peak retained: {format_bytes(retention['max_retained_bytes'])} "
            f"({retention['max_retained_bytes']} bytes)"
        )
        for boundary in retention["boundaries"]:
            print(
                f"  after batch {boundary['after_batch']}: "
                f"{format_bytes(boundary['retained_bytes'])}"
            )
        if plan.get("budget"):
            b = plan["budget"]
            print(f"budget limit: {format_bytes(b['limit_bytes'])} exceeded={b['exceeded']}")
        if plan.get("metric_optimization"):
            opt = plan["metric_optimization"]
            if opt["supported"]:
                print(
                    f"compact optimization: min reduction={opt['min_reduction']:.6f} "
                    f"reduced_95={opt['reduced_95']}"
                )
            else:
                print(f"compact optimization: abstained ({opt['reason']})")
    if args.fail_on_budget and plan.get("budget", {}).get("exceeded"):
        return 1
    return 0


def _cmd_optimize(args: argparse.Namespace) -> int:
    try:
        config = _load_json(args.input)
        result = plan_optimization(config)
    except ConfigError as exc:
        print(f"evalfootprint optimize: error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    if not result["supported"]:
        return 1
    return 0


def _cmd_metric(args: argparse.Namespace) -> int:
    try:
        spec = json.loads(args.spec)
    except json.JSONDecodeError:
        spec = args.spec
    plan = plan_metric_reduction(spec)
    payload = {
        "scope": SCOPE,
        "scope_note": SCOPE_NOTE,
        "supported": plan["supported"],
        "abstain": plan["abstain"],
        "reason": plan["reason"],
        "spec": plan["spec"],
        "layout": plan["layout"],
    }
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))
    return 0 if plan["supported"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evalfootprint",
        description=(
            "Predict Hugging Face Trainer evaluation prediction-storage retention and "
            "generate verified metric-preserving compact predictions."
        ),
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_version = sub.add_parser("version", help="print package version")
    p_version.set_defaults(func=_cmd_version)

    p_reference = sub.add_parser(
        "reference", help="print the published (22162,36,50265) float32 allocation"
    )
    p_reference.set_defaults(func=_cmd_reference)

    p_plan = sub.add_parser("plan", help="predict prediction-retention timeline from JSON")
    p_plan.add_argument("--input", required=True)
    p_plan.add_argument("--budget-bytes", type=int)
    p_plan.add_argument("--json", action="store_true")
    p_plan.add_argument("--fail-on-budget", action="store_true")
    p_plan.set_defaults(func=_cmd_plan)

    p_opt = sub.add_parser(
        "optimize", help="plan compact metric-preserving preprocess reduction from JSON"
    )
    p_opt.add_argument("--input", required=True)
    p_opt.set_defaults(func=_cmd_optimize)

    p_metric = sub.add_parser(
        "metric", help="show whether a declarative metric is supported"
    )
    p_metric.add_argument("--spec", required=True)
    p_metric.set_defaults(func=_cmd_metric)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, OSError) as exc:
        print(f"evalfootprint: error: {exc}", file=sys.stderr)
        return 2


__all__ = ["build_parser", "main"]
