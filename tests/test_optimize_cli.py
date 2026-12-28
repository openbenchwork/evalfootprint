"""Optimization planner, abstention, and CLI tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from helpers import ParameterlessLM, TinyConfig  # noqa: F401 - import smoke

from evalfootprint.cli import main as cli_main
from evalfootprint.optimize import check_unsupported_metric, plan_optimization
from evalfootprint.schema import SCOPE


def _config(metric: dict | str | None = None) -> dict:
    cfg = {
        "training_args": {
            "eval_batch_size": 4,
            "eval_accumulation_steps": 2,
            "eval_do_concat_batches": True,
        },
        "dataset": {"lengths": [3, 5, 7, 9, 11, 2, 6, 8, 4, 10, 12, 5, 7]},
        "output": {"vocab_size": 32000, "dtype": "float16"},
    }
    if metric is not None:
        cfg["metric"] = metric
    return cfg


@pytest.mark.parametrize(
    "metric",
    [
        {"name": "top1_accuracy"},
        {"name": "topk_accuracy", "k": 4},
        {"name": "token_accuracy"},
        {"name": "token_nll"},
    ],
)
def test_plan_optimization_reduces_large_vocab(metric: dict) -> None:
    plan = plan_optimization(_config(metric))
    assert plan["scope"] == SCOPE
    assert plan["supported"] is True
    assert plan["abstain"] is False
    assert plan["reduced_95"] is True
    assert plan["min_reduction"] >= 0.95
    assert len(plan["baseline_boundaries"]) == len(plan["optimized_boundaries"]) == 2
    assert all(
        opt < base
        for base, opt in zip(
            plan["baseline_boundaries"], plan["optimized_boundaries"], strict=True
        )
    )
    assert plan["baseline_max_bytes"] > plan["optimized_max_bytes"]


def test_plan_optimization_abstains_and_check_unsupported() -> None:
    missing = plan_optimization(_config(None))
    assert missing["supported"] is False
    assert missing["abstain"] is True
    assert missing["baseline_boundaries"] == []
    assert missing["reason"]

    bad = plan_optimization(_config(lambda preds, labels: 1.0))
    assert bad["supported"] is False
    assert bad["abstain"] is True
    assert bad["reason"]

    checked = check_unsupported_metric({"name": "custom_unknown"})
    assert checked["abstained"] is True
    assert checked["unsafe_recommendation"] is False
    assert checked["preprocess_recommended"] is False
    assert checked["streaming_recommended"] is False

    weird = check_unsupported_metric({"name": "top1_accuracy", "extra": 1})
    assert weird["abstained"] is True
    assert weird["unsafe_recommendation"] is False


def test_cli_version_reference_metric_and_plan(tmp_path: Path, capsys) -> None:
    assert cli_main(["version"]) == 0
    assert capsys.readouterr().out.strip() == "0.1.0"

    assert cli_main(["reference"]) == 0
    ref = json.loads(capsys.readouterr().out)
    assert ref["reference_bytes"] == 160412101920
    assert ref["scope"] == SCOPE

    assert cli_main(["metric", "--spec", '{"name":"topk_accuracy","k":3}']) == 0
    metric_ok = json.loads(capsys.readouterr().out)
    assert metric_ok["supported"] is True
    assert cli_main(["metric", "--spec", '{"name":"custom_metric"}']) == 1
    metric_bad = json.loads(capsys.readouterr().out)
    assert metric_bad["abstained"] is True if "abstained" in metric_bad else metric_bad["abstain"] is True

    cfg_path = tmp_path / "plan.json"
    cfg_path.write_text(json.dumps(_config({"name": "top1_accuracy"})), encoding="utf-8")
    assert cli_main(["plan", "--input", str(cfg_path), "--json", "--budget-bytes", "10"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["scope"] == SCOPE
    assert plan["budget"]["exceeded"] is True
    assert plan["metric_optimization"]["supported"] is True
    assert (
        cli_main(
            [
                "plan",
                "--input",
                str(cfg_path),
                "--budget-bytes",
                "10",
                "--fail-on-budget",
            ]
        )
        == 1
    )
    capsys.readouterr()


def test_cli_optimize_supported_unsupported_errors(tmp_path: Path, capsys) -> None:
    supported = tmp_path / "opt_ok.json"
    supported.write_text(json.dumps(_config({"name": "token_nll"})), encoding="utf-8")
    assert cli_main(["optimize", "--input", str(supported)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["supported"] is True and out["reduced_95"] is True
    assert out["scope"] == SCOPE

    unsupported = tmp_path / "opt_bad.json"
    unsupported.write_text(
        json.dumps(_config({"name": "custom_profit_metric"})), encoding="utf-8"
    )
    assert cli_main(["optimize", "--input", str(unsupported)]) == 1
    out2 = json.loads(capsys.readouterr().out)
    assert out2["supported"] is False and out2["abstain"] is True

    assert cli_main(["plan", "--input", str(tmp_path / "missing.json")]) == 2
    assert "error" in capsys.readouterr().err
    bad = tmp_path / "bad.json"
    bad.write_text("{nope", encoding="utf-8")
    assert cli_main(["plan", "--input", str(bad)]) == 2
    assert "invalid JSON" in capsys.readouterr().err
