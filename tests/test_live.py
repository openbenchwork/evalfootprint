"""Live tests against real EvalLoopContainer and a parameterless real Trainer model."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
from helpers import (
    ParameterlessLM,
    TinyConfig,
    TinyDataset,
    collate,
    observed_container_boundaries,
)
from transformers import Trainer, TrainingArguments

from evalfootprint.metrics import plan_metric_reduction
from evalfootprint.planner import predict_retention
from evalfootprint.schema import BatchSpec


def test_live_container_matches_planner() -> None:
    batches = [
        BatchSpec(2, 5),
        BatchSpec(3, 7),
        BatchSpec(2, 4),
        BatchSpec(1, 9),
        BatchSpec(2, 6),
    ]
    cases = [
        (True, None, "float32", None),
        (False, 2, "float16", None),
        (True, 2, "bfloat16", None),
        (True, 3, "float32", {"name": "top1_accuracy"}),
        (False, 1, "float16", {"name": "topk_accuracy", "k": 3}),
        (True, 2, "float32", {"name": "token_nll"}),
    ]
    for concat, acc, dtype, metric_spec in cases:
        layout = plan_metric_reduction(metric_spec)["layout"] if metric_spec else None
        if layout is None:
            torch_dtype = getattr(torch, dtype)
            trailing: tuple[int, ...] = (23,)
        else:
            torch_dtype = getattr(torch, layout["torch_dtype"])
            trailing = tuple(layout["trailing"])
        tensor_batches = [
            torch.zeros((b.size, b.seq_len) + trailing, dtype=torch_dtype)
            for b in batches
        ]
        observed = observed_container_boundaries(tensor_batches, acc, concat)
        predicted_report = predict_retention(
            batches,
            vocab_size=23,
            dtype=dtype,
            accumulation_steps=acc,
            do_concat_batches=concat,
            compact_layout=layout,
        )
        predicted = [int(b["retained_bytes"]) for b in predicted_report["boundaries"]]
        assert predicted == observed, (concat, acc, dtype, metric_spec)


def test_live_real_trainer_with_parameterless_model() -> None:
    specs = [
        {"name": "token_nll"},
        {"name": "top1_accuracy"},
        {"name": "token_accuracy"},
        {"name": "topk_accuracy", "k": 3},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        for idx, spec in enumerate(specs):
            model = ParameterlessLM(TinyConfig(vocab_size=31))
            plan = plan_metric_reduction(spec)
            args = TrainingArguments(
                output_dir=str(Path(tmp) / f"run-{idx}"),
                per_device_eval_batch_size=2,
                eval_accumulation_steps=2,
                report_to=[],
                use_cpu=True,
                remove_unused_columns=False,
                dataloader_drop_last=False,
                disable_tqdm=True,
            )
            trainer = Trainer(
                model=model,
                args=args,
                eval_dataset=TinyDataset(n=7, vocab=31),
                data_collator=collate,
                compute_metrics=plan["compute_metrics"],
                preprocess_logits_for_metrics=plan["preprocess"],
            )
            metrics = trainer.evaluate()
            key = f"eval_{spec['name']}"
            assert key in metrics, metrics
            value = float(metrics[key])
            assert value == value  # not NaN
            if spec["name"] == "token_nll":
                assert value > 0.0
            else:
                assert 0.0 <= value <= 1.0
