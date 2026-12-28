#!/usr/bin/env python3
"""Evaluate the pre-registered EvalFootprint gate from checked-in reports.

Writes reports/gate.json and root gate-report.json; --check verifies freshness
and passing status.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evalfootprint import gate as gate_mod  # noqa: E402

REPORTS = ROOT / "reports"


def build_gate() -> dict:
    return gate_mod.evaluate_reports(REPORTS)


def render_gate(gate: dict) -> str:
    return gate_mod.render_gate(gate, REPORTS)


def _write_outputs(text: str) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "gate.json").write_text(text, encoding="utf-8")
    if REPORTS.resolve() == (ROOT / "reports").resolve():
        (ROOT / "gate-report.json").write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    gate = build_gate()
    text = render_gate(gate)
    out = REPORTS / "gate.json"
    if args.check:
        if not out.is_file():
            print("reports/gate.json missing", file=sys.stderr)
            return 1
        if out.read_text(encoding="utf-8") != text:
            print("reports/gate.json is stale relative to reports", file=sys.stderr)
            return 1
        if REPORTS.resolve() == (ROOT / "reports").resolve():
            root_report = ROOT / "gate-report.json"
            if not root_report.is_file() or root_report.read_text(encoding="utf-8") != text:
                print("gate-report.json is missing or stale relative to reports", file=sys.stderr)
                return 1
        if not gate["gate_passed"]:
            print("gate is fresh but gate_passed=false", file=sys.stderr)
            return 1
        print(json.dumps({"fresh": True, "gate_passed": True, "scope": gate["scope"]}))
        return 0
    _write_outputs(text)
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
    for c in gate["criteria"]:
        observed = json.dumps(c["observed"], sort_keys=True)
        print(f"  {c['id']}: passed={c['passed']} observed={observed}")
    for k in gate["kill_criteria"]:
        observed = json.dumps(k["observed"], sort_keys=True)
        print(f"  {k['id']}: triggered={k['triggered']} observed={observed}")
    return 0 if gate["gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
