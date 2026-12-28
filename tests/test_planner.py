"""Schema, reference allocation, and retention planner tests."""

from __future__ import annotations

import pytest

from evalfootprint.metrics import metric_layout
from evalfootprint.planner import plan_evaluation, predict_retention
from evalfootprint.schema import (
    PUBLISHED_BYTES,
    PUBLISHED_SHAPE,
    SCOPE,
    BatchSpec,
    ConfigError,
    allocation_bytes,
    dataset_batches,
    normalize_training_args,
    parse_plan_config,
    published_reference,
)


def test_published_reference_allocation_exact() -> None:
    assert allocation_bytes(PUBLISHED_SHAPE, "float32") == 160_412_101_920
    ref = published_reference()
    assert ref["reference_bytes"] == PUBLISHED_BYTES
    assert ref["shape"] == [22162, 36, 50265]
    assert ref["dtype"] == "float32"
    assert ref["scope"] == SCOPE
    assert ref["gib"] == pytest.approx(149.39541175961494)
    with pytest.raises(ConfigError):
        allocation_bytes((0, 3, 4), "float32")
    with pytest.raises(ConfigError):
        allocation_bytes((2, 3, 4), "int64")


def test_retention_formula_hand_calculated() -> None:
    batches = [BatchSpec(2, 5), BatchSpec(3, 7), BatchSpec(2, 4)]
    full = predict_retention(batches, vocab_size=10, dtype="float32")
    assert full["boundary_count"] == 1
    assert [b["retained_bytes"] for b in full["boundaries"]] == [7 * 7 * 10 * 4]

    acc2 = predict_retention(
        batches, vocab_size=10, dtype="float32", accumulation_steps=2
    )
    assert [b["after_batch"] for b in acc2["boundaries"]] == [2, 3]
    assert [b["retained_bytes"] for b in acc2["boundaries"]] == [
        5 * 7 * 10 * 4,
        7 * 7 * 10 * 4,
    ]

    no_concat = predict_retention(
        batches,
        vocab_size=10,
        dtype="float32",
        accumulation_steps=2,
        do_concat_batches=False,
    )
    assert [b["retained_bytes"] for b in no_concat["boundaries"]] == [
        (2 * 5 + 3 * 7) * 10 * 4,
        (2 * 5 + 3 * 7 + 2 * 4) * 10 * 4,
    ]

    bf16 = predict_retention(batches[:1], vocab_size=10, dtype="bfloat16")
    # bfloat16 tensors are numpified to float32 (4 bytes) before retention.
    assert bf16["boundaries"][0]["retained_bytes"] == 2 * 5 * 10 * 4
    fp16 = predict_retention(batches[:1], vocab_size=10, dtype="float16")
    assert fp16["boundaries"][0]["retained_bytes"] == 2 * 5 * 10 * 2

    topk_layout = metric_layout({"name": "topk_accuracy", "k": 3})
    topk = predict_retention(
        batches, vocab_size=10, dtype="float32", compact_layout=topk_layout
    )
    assert topk["boundaries"][0]["retained_bytes"] == 7 * 7 * 3 * 8

    batch_eval = predict_retention(
        batches, vocab_size=10, dtype="float32", batch_eval_metrics=True
    )
    assert batch_eval["boundaries"] == []
    assert batch_eval["max_retained_bytes"] == 0


def test_dataset_parsing_lengths_histogram_and_validation() -> None:
    batches = dataset_batches({"lengths": [4, 5, 6, 7, 3]}, 2)
    assert [(b.size, b.seq_len) for b in batches] == [(2, 5), (2, 7), (1, 3)]
    hist = dataset_batches({"histogram": {"4": 2, "6": 3}}, 2)
    assert [(b.size, b.seq_len) for b in hist] == [(2, 4), (2, 6), (1, 6)]
    direct = dataset_batches({"batches": [{"size": 2, "seq_len": 4}]}, 2)
    assert direct == [BatchSpec(2, 4)]
    with pytest.raises(ConfigError):
        dataset_batches({"lengths": []}, 2)
    with pytest.raises(ConfigError):
        dataset_batches({"lengths": [0, 2]}, 2)
    with pytest.raises(ConfigError):
        dataset_batches({}, 2)
    args = normalize_training_args(
        {
            "per_device_eval_batch_size": 3,
            "eval_accumulation_steps": 2,
            "eval_do_concat_batches": False,
            "batch_eval_metrics": True,
        }
    )
    assert args == {
        "eval_batch_size": 3,
        "eval_accumulation_steps": 2,
        "eval_do_concat_batches": False,
        "batch_eval_metrics": True,
    }
    with pytest.raises(ConfigError):
        normalize_training_args({"eval_batch_size": 0})
    with pytest.raises(ConfigError):
        parse_plan_config({"dataset": {"lengths": [2]}, "output": {"vocab_size": 0}})


def test_plan_evaluation_budget_and_metric_optimization() -> None:
    config = {
        "training_args": {
            "eval_batch_size": 3,
            "eval_accumulation_steps": 2,
            "eval_do_concat_batches": True,
        },
        "dataset": {"lengths": [4, 5, 6, 7, 8, 9, 10]},
        "output": {"vocab_size": 32000, "dtype": "float32"},
        "metric": {"name": "topk_accuracy", "k": 3},
    }
    plan = plan_evaluation(config, budget_bytes=100)
    assert plan["scope"] == SCOPE
    assert plan["batches"] == 3
    assert plan["logits_retention"]["batches"] == 3
    assert plan["budget"]["exceeded"] is True
    assert plan["budget"]["first_exceeded"]["after_batch"] == 2
    opt = plan["metric_optimization"]
    assert opt["supported"] is True
    assert opt["abstain"] is False
    assert opt["reduced_95"] is True
    assert opt["min_reduction"] >= 0.95
    assert all(
        o < b
        for b, o in zip(
            opt["baseline_boundaries"], opt["optimized_boundaries"], strict=True
        )
    )

    unsupported_config = dict(config, metric=lambda predictions, labels: 1.0)
    unsupported_plan = plan_evaluation(unsupported_config)
    assert unsupported_plan["metric_optimization"]["supported"] is False
    assert unsupported_plan["metric_optimization"]["abstain"] is True
