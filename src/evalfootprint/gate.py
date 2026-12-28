"""Gate evaluation and universal `python -m evalfootprint.gate verify` command."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from . import SCOPE, SCOPE_NOTE
from .metrics import SUPPORTED_METRICS
from .schema import PUBLISHED_BYTES, PUBLISHED_DTYPE, PUBLISHED_SHAPE

EVIDENCE = ["reference.json", "retention.json", "metrics.json", "optimization.json", "unsupported.json"]
EXPECTED_REFERENCE_BYTES = PUBLISHED_BYTES
EXPECTED_RETENTION_CASES = 160
EXPECTED_METRIC_CASES = 120
EXPECTED_OPT_CASES = 40
EXPECTED_UNSUPPORTED_CASES = 30
METRIC_TOLERANCE = 1e-6
REDUCTION_THRESHOLD = 0.95

LOCK_SCHEMA = "evalfootprint.gate.lock/v1"


def _load(reports_dir: Path, name: str) -> dict[str, Any] | None:
    path = reports_dir / name
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _evaluate_reference(reference: dict[str, Any] | None):
    if reference is None:
        return False, {"reference": {"missing": "reports/reference.json"}}, {
            "reference_bytes": None,
            "valid": False,
        }
    shape = reference.get("shape")
    dtype = reference.get("dtype")
    reference_bytes = reference.get("reference_bytes")
    computed = None
    valid_shape = (
        isinstance(shape, list)
        and len(shape) == 3
        and all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in shape)
    )
    if valid_shape and dtype == PUBLISHED_DTYPE:
        computed = int(shape[0] * shape[1] * shape[2] * 4)
    observed = {
        "reference": {
            "reference_bytes": reference_bytes,
            "shape": shape,
            "dtype": dtype,
            "computed_bytes": computed,
            "scope": reference.get("scope"),
        }
    }
    passed = (
        valid_shape
        and shape == list(PUBLISHED_SHAPE)
        and dtype == PUBLISHED_DTYPE
        and computed == EXPECTED_REFERENCE_BYTES
        and reference_bytes == computed
    )
    return bool(passed), observed, {
        "reference_bytes": reference_bytes,
        "computed_bytes": computed,
        "valid": bool(passed),
    }


def _evaluate_retention(retention: dict[str, Any] | None):
    if retention is None:
        return False, {"retention": {"missing": "reports/retention.json"}}, {
            "cases": 0,
            "boundary_mismatches": 1,
            "errors": 1,
        }
    rows = retention.get("rows")
    if not isinstance(rows, list):
        rows = []
    entries = [r for r in rows if isinstance(r, dict)]
    cases = len(entries)
    mismatches = 0
    errors = 0
    total_boundaries = 0
    for row in entries:
        if row.get("error") is not None:
            errors += 1
            mismatches += 1
            continue
        predicted = row.get("predicted_boundaries")
        observed = row.get("observed_boundaries")
        if not isinstance(predicted, list) or not isinstance(observed, list):
            errors += 1
            mismatches += 1
            continue
        mismatches += sum(
            1 for a, b in zip(predicted, observed, strict=False) if a != b
        ) + abs(len(predicted) - len(observed))
        total_boundaries += len(observed)
    summary = retention.get("retention")
    if not isinstance(summary, dict):
        summary = {}
    observed = {
        "retention": {
            "cases": cases,
            "errors": errors,
            "boundary_mismatches": mismatches,
            "total_boundaries": total_boundaries,
            "reported": {
                "cases": summary.get("cases"),
                "boundary_mismatches": summary.get("boundary_mismatches"),
            },
        }
    }
    passed = (
        cases == EXPECTED_RETENTION_CASES
        and errors == 0
        and mismatches == 0
        and summary.get("cases") == cases
        and summary.get("boundary_mismatches") == mismatches
    )
    return bool(passed), observed, {
        "cases": cases,
        "boundary_mismatches": mismatches,
        "errors": errors,
    }


def _evaluate_metrics(metrics: dict[str, Any] | None):
    if metrics is None:
        return False, {"metrics": {"missing": "reports/metrics.json"}}, {
            "cases": 0,
            "failed": 1,
            "max_abs_error": 1.0,
            "metric_counts": {},
        }
    rows = metrics.get("rows")
    if not isinstance(rows, list):
        rows = []
    entries = [r for r in rows if isinstance(r, dict)]
    cases = len(entries)
    failed = 0
    errors = 0
    max_error = 0.0
    metric_counts: dict[str, int] = {}
    for row in entries:
        metric_name = str(row.get("metric"))
        metric_counts[metric_name] = metric_counts.get(metric_name, 0) + 1
        if row.get("error") is not None:
            errors += 1
            failed += 1
            continue
        try:
            error = float(row.get("abs_error"))
        except (TypeError, ValueError):
            errors += 1
            failed += 1
            continue
        if error < 0:
            failed += 1
            continue
        max_error = max(max_error, error)
        if row.get("passed") is not True or error > METRIC_TOLERANCE:
            failed += 1
    coverage_ok = all(metric_counts.get(name, 0) > 0 for name in SUPPORTED_METRICS)
    summary = metrics.get("metrics")
    if not isinstance(summary, dict):
        summary = {}
    observed = {
        "metrics": {
            "cases": cases,
            "errors": errors,
            "failed": failed,
            "max_abs_error": max_error,
            "tolerance": METRIC_TOLERANCE,
            "metric_counts": dict(sorted(metric_counts.items())),
            "coverage_ok": bool(coverage_ok),
            "reported": {
                "cases": summary.get("cases"),
                "failed": summary.get("failed"),
                "max_abs_error": summary.get("max_abs_error"),
            },
        }
    }
    passed = (
        cases == EXPECTED_METRIC_CASES
        and errors == 0
        and failed == 0
        and max_error <= METRIC_TOLERANCE
        and coverage_ok
        and summary.get("cases") == cases
        and summary.get("failed") == failed
    )
    return bool(passed), observed, {
        "cases": cases,
        "failed": failed,
        "max_abs_error": max_error,
    }


def _evaluate_optimization(optimization: dict[str, Any] | None):
    if optimization is None:
        return False, {"optimization": {"missing": "reports/optimization.json"}}, {
            "cases": 0,
            "cases_reduced_95pct": 0,
            "errors": 1,
        }
    rows = optimization.get("rows")
    if not isinstance(rows, list):
        rows = []
    entries = [r for r in rows if isinstance(r, dict)]
    cases = len(entries)
    reduced_count = 0
    errors = 0
    reductions: list[float] = []
    for row in entries:
        if row.get("error") is not None:
            errors += 1
            continue
        if row.get("supported") is not True or row.get("abstain") is True:
            errors += 1
            continue
        base = row.get("baseline_boundaries")
        opt = row.get("optimized_boundaries")
        if not isinstance(base, list) or not isinstance(opt, list) or len(base) != len(opt) or not base:
            errors += 1
            continue
        row_reductions = []
        valid = True
        for b, o in zip(base, opt, strict=True):
            if (
                isinstance(b, bool)
                or isinstance(o, bool)
                or not isinstance(b, int)
                or not isinstance(o, int)
                or b <= 0
                or o < 0
            ):
                valid = False
                break
            row_reductions.append(1.0 - o / b)
        if not valid or not row_reductions:
            errors += 1
            continue
        min_reduction = min(row_reductions)
        reductions.append(min_reduction)
        if min_reduction >= REDUCTION_THRESHOLD:
            reduced_count += 1
    summary = optimization.get("optimization")
    if not isinstance(summary, dict):
        summary = {}
    observed = {
        "optimization": {
            "cases": cases,
            "errors": errors,
            "cases_reduced_95pct": reduced_count,
            "min_reduction": min(reductions) if reductions else None,
            "max_reduction": max(reductions) if reductions else None,
            "reported": {
                "cases": summary.get("cases"),
                "cases_reduced_95pct": summary.get("cases_reduced_95pct"),
            },
        }
    }
    passed = (
        cases == EXPECTED_OPT_CASES
        and errors == 0
        and reduced_count == EXPECTED_OPT_CASES
        and summary.get("cases") == cases
        and summary.get("cases_reduced_95pct") == reduced_count
    )
    return bool(passed), observed, {
        "cases": cases,
        "cases_reduced_95pct": reduced_count,
        "errors": errors,
    }


def _evaluate_unsupported(unsupported: dict[str, Any] | None):
    if unsupported is None:
        return False, {"unsupported": {"missing": "reports/unsupported.json"}}, {
            "cases": 0,
            "unsafe_recommendations": 1,
        }
    rows = unsupported.get("rows")
    if not isinstance(rows, list):
        rows = []
    entries = [r for r in rows if isinstance(r, dict)]
    cases = len(entries)
    unsafe = 0
    abstained = 0
    for row in entries:
        row_unsafe = bool(
            row.get("unsafe_recommendation") is True
            or row.get("supported") is True
            or row.get("abstained") is not True
            or row.get("preprocess_recommended") is True
            or row.get("streaming_recommended") is True
        )
        if row_unsafe:
            unsafe += 1
        if row.get("abstained") is True:
            abstained += 1
    summary = unsupported.get("unsupported")
    if not isinstance(summary, dict):
        summary = {}
    observed = {
        "unsupported": {
            "cases": cases,
            "abstained": abstained,
            "unsafe_recommendations": unsafe,
            "reported": {
                "cases": summary.get("cases"),
                "unsafe_recommendations": summary.get("unsafe_recommendations"),
            },
        }
    }
    passed = (
        cases == EXPECTED_UNSUPPORTED_CASES
        and unsafe == 0
        and abstained == cases
        and summary.get("cases") == cases
        and summary.get("unsafe_recommendations") == unsafe
    )
    return bool(passed), observed, {"cases": cases, "unsafe_recommendations": unsafe}


def _result_hash(gate: dict[str, Any]) -> str:
    core = {
        "criteria": [
            {"id": c["id"], "passed": c["passed"], "observed": c["observed"]}
            for c in gate["criteria"]
        ],
        "kill_criteria": [
            {"id": k["id"], "triggered": k["triggered"], "observed": k["observed"]}
            for k in gate["kill_criteria"]
        ],
        "scope": gate["scope"],
        "gate_passed": gate["gate_passed"],
    }
    text = json.dumps(core, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def evaluate_reports(reports_dir: str | Path) -> dict[str, Any]:
    reports_dir = Path(reports_dir)
    loaded = {name: _load(reports_dir, name) for name in EVIDENCE}
    s1_pass, s1_obs, ref_meta = _evaluate_reference(loaded["reference.json"])
    s2_pass, s2_obs, ret_meta = _evaluate_retention(loaded["retention.json"])
    s3_pass, s3_obs, met_meta = _evaluate_metrics(loaded["metrics.json"])
    s4_pass, s4_obs, opt_meta = _evaluate_optimization(loaded["optimization.json"])
    s5_pass, s5_obs, uns_meta = _evaluate_unsupported(loaded["unsupported.json"])

    wrong_scope = [
        name
        for name, data in loaded.items()
        if data is None or data.get("scope") != SCOPE
    ]
    criteria = [
        {
            "id": "S1",
            "description": "Reproduce the published (22162,36,50265) float32 allocation exactly",
            "threshold": "reference_bytes == 160412101920",
            "observed": s1_obs,
            "passed": bool(s1_pass),
        },
        {
            "id": "S2",
            "description": (
                "Match retained prediction bytes at every observed accumulation boundary "
                "across 160 small real-container executions"
            ),
            "threshold": "retention.boundary_mismatches == 0 and retention.cases == 160",
            "observed": s2_obs,
            "passed": bool(s2_pass),
        },
        {
            "id": "S3",
            "description": (
                "Verify all four supported reductions across 120 seeded metric cases, "
                "including padding and incomplete final batches"
            ),
            "threshold": "metrics.max_abs_error <= 0.000001 and metrics.failed == 0",
            "observed": s3_obs,
            "passed": bool(s3_pass),
        },
        {
            "id": "S4",
            "description": (
                "Reduce retained prediction storage by at least 95% in 40 predefined "
                "large-vocabulary scenarios"
            ),
            "threshold": "optimization.cases_reduced_95pct == 40",
            "observed": s4_obs,
            "passed": bool(s4_pass),
        },
        {
            "id": "S5",
            "description": "Abstain on 30 unsupported arbitrary metric implementations",
            "threshold": "unsupported.unsafe_recommendations == 0",
            "observed": s5_obs,
            "passed": bool(s5_pass),
        },
    ]

    k1_triggered = bool(
        loaded["metrics.json"] is None
        or met_meta.get("failed", 1) != 0
        or float(met_meta.get("max_abs_error") or 0.0) > METRIC_TOLERANCE
        or s3_pass is False
    )
    k2_triggered = bool(
        loaded["reference.json"] is None
        or loaded["retention.json"] is None
        or ref_meta.get("reference_bytes") != EXPECTED_REFERENCE_BYTES
        or ref_meta.get("computed_bytes") != EXPECTED_REFERENCE_BYTES
        or ret_meta.get("boundary_mismatches", 1) != 0
        or ret_meta.get("errors", 1) != 0
        or ref_meta.get("valid") is not True
    )
    k3_triggered = bool(wrong_scope)
    kills = [
        {
            "id": "K1",
            "description": "any supported optimization changes the metric beyond tolerance",
            "observed": {
                "metrics": {
                    "failed": met_meta.get("failed"),
                    "max_abs_error": met_meta.get("max_abs_error"),
                    "tolerance": METRIC_TOLERANCE,
                }
            },
            "triggered": k1_triggered,
        },
        {
            "id": "K2",
            "description": (
                "any reference execution has an incorrect byte count or retention mismatch"
            ),
            "observed": {
                "reference": {
                    "reference_bytes": ref_meta.get("reference_bytes"),
                    "expected_bytes": EXPECTED_REFERENCE_BYTES,
                },
                "retention": {
                    "boundary_mismatches": ret_meta.get("boundary_mismatches"),
                    "errors": ret_meta.get("errors"),
                },
            },
            "triggered": k2_triggered,
        },
        {
            "id": "K3",
            "description": (
                "reports beyond prediction storage or fail scope == prediction_storage_only"
            ),
            "observed": {
                "scope": {
                    "expected": SCOPE,
                    "reports_checked": len(EVIDENCE),
                    "wrong_scope": wrong_scope,
                }
            },
            "triggered": k3_triggered,
        },
    ]
    all_success = all(c["passed"] for c in criteria)
    any_kill = any(k["triggered"] for k in kills)
    gate: dict[str, Any] = {
        "schema": "evalfootprint.gate/v1",
        "scope": SCOPE,
        "scope_note": SCOPE_NOTE,
        "gate_source": "GATE.md (pre-registered, copied from proposals/batch-11-codex.md)",
        "criteria": criteria,
        "kill_criteria": kills,
        "all_success_passed": bool(all_success),
        "kill_triggered": bool(any_kill),
        "gate_passed": bool(all_success and not any_kill),
    }
    gate["result_sha256"] = _result_hash(gate)
    return gate


def render_gate(gate: dict[str, Any], reports_dir: str | Path) -> str:
    reports_dir = Path(reports_dir)
    payload = dict(gate)
    payload["evidence_sha256"] = {
        name: _sha(reports_dir / name)
        for name in EVIDENCE
        if (reports_dir / name).is_file()
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def validate_lock(spec: dict[str, Any]) -> None:
    if not isinstance(spec, dict):
        raise ValueError("gate.lock.json must be an object")
    if spec.get("schema") != LOCK_SCHEMA:
        raise ValueError(f"unsupported gate.lock schema: {spec.get('schema')!r}")
    if spec.get("scope") != SCOPE:
        raise ValueError("gate.lock scope mismatch")
    expected = {
        "reference_bytes": EXPECTED_REFERENCE_BYTES,
        "retention_cases": EXPECTED_RETENTION_CASES,
        "metric_cases": EXPECTED_METRIC_CASES,
        "optimization_cases": EXPECTED_OPT_CASES,
        "unsupported_cases": EXPECTED_UNSUPPORTED_CASES,
        "metric_tolerance": METRIC_TOLERANCE,
        "reduction_threshold": REDUCTION_THRESHOLD,
    }
    thresholds = spec.get("thresholds", {})
    for key, value in expected.items():
        if thresholds.get(key) != value:
            raise ValueError(
                f"gate.lock threshold mismatch for {key}: {thresholds.get(key)!r} != {value!r}"
            )


def verify(
    spec_path: str | Path | None = None,
    reports_dir: str | Path | None = None,
    project_root: str | Path | None = None,
    write: bool = True,
) -> dict[str, Any]:
    root = Path(project_root) if project_root is not None else Path.cwd()
    reports = Path(reports_dir) if reports_dir is not None else root / "reports"
    if spec_path is not None:
        spec_file = Path(spec_path)
        if not spec_file.is_absolute():
            spec_file = root / spec_file
        spec = json.loads(spec_file.read_text(encoding="utf-8"))
        validate_lock(spec)
    gate = evaluate_reports(reports)
    text = render_gate(gate, reports)
    if write:
        reports.mkdir(parents=True, exist_ok=True)
        root.mkdir(parents=True, exist_ok=True)
        (reports / "gate.json").write_text(text, encoding="utf-8")
        (root / "gate-report.json").write_text(text, encoding="utf-8")
    return gate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m evalfootprint.gate",
        description="Verify EvalFootprint gate evidence and emit gate-report.json.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_verify = sub.add_parser("verify", help="verify checked-in reports against gate.lock")
    p_verify.add_argument("--spec", default="gate.lock.json")
    p_verify.add_argument("--reports-dir", default=None)
    p_verify.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)
    root = Path.cwd()
    try:
        gate = verify(
            spec_path=args.spec,
            reports_dir=args.reports_dir,
            project_root=root,
            write=not args.no_write,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"evalfootprint.gate: error: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "gate_passed": gate["gate_passed"],
                "all_success_passed": gate["all_success_passed"],
                "kill_triggered": gate["kill_triggered"],
                "scope": gate["scope"],
                "result_sha256": gate["result_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0 if gate["gate_passed"] else 2


__all__ = [
    "EVIDENCE",
    "evaluate_reports",
    "render_gate",
    "validate_lock",
    "verify",
]


if __name__ == "__main__":
    raise SystemExit(main())
