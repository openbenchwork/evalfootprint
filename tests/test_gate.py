"""Gate evaluation, scope enforcement, tamper detection, and lockfile tests."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from evalfootprint import gate as gate_api

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
EVIDENCE = [
    "reference.json",
    "retention.json",
    "metrics.json",
    "optimization.json",
    "unsupported.json",
]


def _load_gate_module() -> ModuleType:
    path = ROOT / "experiments" / "check_gate.py"
    spec = importlib.util.spec_from_file_location("evalfootprint_check_gate", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _copy_reports(tmp_path: Path) -> None:
    tmp_path.mkdir(parents=True, exist_ok=True)
    for name in EVIDENCE + ["gate.json"]:
        shutil.copy2(REPORTS / name, tmp_path / name)


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_gate_fresh_passed_and_root_report_matches() -> None:
    module = _load_gate_module()
    gate = module.build_gate()
    text = module.render_gate(gate)
    assert text == (REPORTS / "gate.json").read_text(encoding="utf-8")
    assert text == (ROOT / "gate-report.json").read_text(encoding="utf-8")
    assert gate["gate_passed"] is True
    assert gate["all_success_passed"] is True
    assert gate["kill_triggered"] is False
    assert gate["scope"] == "prediction_storage_only"
    assert all(c["passed"] for c in gate["criteria"])
    assert all(not k["triggered"] for k in gate["kill_criteria"])
    assert module.main(["--check"]) == 0


def test_reports_path_free_scoped_and_gate_fields() -> None:
    for name in EVIDENCE:
        path = REPORTS / name
        assert path.is_file(), name
        text = path.read_text(encoding="utf-8")
        data = json.loads(text)
        assert data["scope"] == "prediction_storage_only"
        assert "/home/" not in text
        assert "/workspaces/" not in text
        assert "/tmp/" not in text
    gate_data = json.loads((ROOT / "gate-report.json").read_text(encoding="utf-8"))
    assert gate_data["scope"] == "prediction_storage_only"

    module = _load_gate_module()
    gate = module.build_gate()
    observed = {c["id"]: c["observed"] for c in gate["criteria"]}
    assert observed["S1"]["reference"]["reference_bytes"] == 160412101920
    assert observed["S2"]["retention"]["cases"] == 160
    assert observed["S2"]["retention"]["boundary_mismatches"] == 0
    assert observed["S3"]["metrics"]["cases"] == 120
    assert observed["S3"]["metrics"]["max_abs_error"] <= 1e-6
    assert observed["S3"]["metrics"]["failed"] == 0
    assert observed["S4"]["optimization"]["cases"] == 40
    assert observed["S4"]["optimization"]["cases_reduced_95pct"] == 40
    assert observed["S5"]["unsupported"]["unsafe_recommendations"] == 0


def test_tampered_reference_fails_s1_and_k2(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "reference.json")
    data["reference_bytes"] = 1
    _write(tmp_path / "reference.json", data)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    kills = {k["id"]: k for k in gate["kill_criteria"]}
    assert crit["S1"]["passed"] is False
    assert kills["K2"]["triggered"] is True


def test_tampered_retention_fails_s2_and_k2(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "retention.json")
    data["rows"][0]["observed_boundaries"][0] += 1
    _write(tmp_path / "retention.json", data)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    kills = {k["id"]: k for k in gate["kill_criteria"]}
    assert crit["S2"]["passed"] is False
    assert crit["S2"]["observed"]["retention"]["boundary_mismatches"] >= 1
    assert kills["K2"]["triggered"] is True


def test_tampered_metrics_fails_s3_and_k1(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "metrics.json")
    data["rows"][0]["abs_error"] = 0.001
    data["rows"][0]["passed"] = False
    _write(tmp_path / "metrics.json", data)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    kills = {k["id"]: k for k in gate["kill_criteria"]}
    assert crit["S3"]["passed"] is False
    assert kills["K1"]["triggered"] is True


def test_tampered_optimization_fails_s4(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "optimization.json")
    row = data["rows"][0]
    row["optimized_boundaries"] = list(row["baseline_boundaries"])
    _write(tmp_path / "optimization.json", data)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    assert crit["S4"]["passed"] is False
    assert crit["S4"]["observed"]["optimization"]["cases_reduced_95pct"] == 39


def test_tampered_unsupported_fails_s5(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "unsupported.json")
    data["rows"][0]["supported"] = True
    data["rows"][0]["abstained"] = False
    data["rows"][0]["preprocess_recommended"] = True
    _write(tmp_path / "unsupported.json", data)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    crit = {c["id"]: c for c in gate["criteria"]}
    assert crit["S5"]["passed"] is False
    assert crit["S5"]["observed"]["unsupported"]["unsafe_recommendations"] >= 1


def test_wrong_scope_triggers_k3(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    _copy_reports(tmp_path)
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    data = _read(tmp_path / "optimization.json")
    data["scope"] = "full_gpu_memory_safe"
    _write(tmp_path / "optimization.json", data)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    kills = {k["id"]: k for k in gate["kill_criteria"]}
    assert kills["K3"]["triggered"] is True
    assert "optimization.json" in kills["K3"]["observed"]["scope"]["wrong_scope"]


def test_missing_reports_fail_closed(tmp_path: Path, monkeypatch) -> None:
    module = _load_gate_module()
    monkeypatch.setattr(module, "REPORTS", tmp_path)
    gate = module.build_gate()
    assert gate["gate_passed"] is False
    assert gate["kill_triggered"] is True
    assert all(not c["passed"] for c in gate["criteria"])
    assert all(k["triggered"] for k in gate["kill_criteria"])


def test_gate_lock_validation_and_verify_writes_reports(tmp_path: Path) -> None:
    lock = json.loads((ROOT / "gate.lock.json").read_text(encoding="utf-8"))
    gate_api.validate_lock(lock)
    bad = json.loads(json.dumps(lock))
    bad["thresholds"]["retention_cases"] = 1
    with pytest.raises(ValueError):
        gate_api.validate_lock(bad)

    tmp_reports = tmp_path / "reports"
    tmp_root = tmp_path / "root"
    _copy_reports(tmp_reports)
    gate = gate_api.verify(
        spec_path=ROOT / "gate.lock.json",
        reports_dir=tmp_reports,
        project_root=tmp_root,
        write=True,
    )
    assert gate["gate_passed"] is True
    assert (tmp_reports / "gate.json").is_file()
    assert (tmp_root / "gate-report.json").is_file()
    assert (
        json.loads((tmp_root / "gate-report.json").read_text(encoding="utf-8"))[
            "result_sha256"
        ]
        == gate["result_sha256"]
    )
