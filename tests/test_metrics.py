"""Metric reduction, compact metric, and streaming accumulator tests."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch
from transformers.trainer_pt_utils import EvalLoopContainer

from evalfootprint.metrics import (
    SUPPORTED_METRICS,
    StreamingMetric,
    compact_metric,
    normalize_metric_spec,
    plan_metric_reduction,
    reference_metric,
)

warnings.filterwarnings("ignore")


def test_normalize_and_plan_supported_and_unsupported() -> None:
    for name in ("top1_accuracy", "token_accuracy", "token_nll"):
        ok, norm, reason = normalize_metric_spec(name)
        assert ok and reason is None and norm is not None
        assert norm["name"] == name
    ok, norm, _ = normalize_metric_spec({"name": "topk_accuracy", "k": 3})
    assert ok and norm is not None and norm["k"] == 3
    assert not normalize_metric_spec({"name": "topk_accuracy"})[0]
    assert not normalize_metric_spec({"name": "topk_accuracy", "k": 0})[0]
    assert not normalize_metric_spec({"name": "unknown"})[0]
    assert not normalize_metric_spec(lambda x, y: 0.0)[0]
    assert not normalize_metric_spec({"name": "top1_accuracy", "extra": 1})[0]
    assert set(SUPPORTED_METRICS) == {
        "top1_accuracy",
        "topk_accuracy",
        "token_accuracy",
        "token_nll",
    }

    plan = plan_metric_reduction({"name": "top1_accuracy"})
    assert plan["supported"] is True and plan["abstain"] is False
    assert callable(plan["preprocess"]) and callable(plan["compute_metrics"])

    bad = plan_metric_reduction(lambda predictions, labels: 0.0)
    assert bad["supported"] is False
    assert bad["abstain"] is True
    assert bad["preprocess"] is None
    assert bad["compute_metrics"] is None
    assert bad["streaming_compute_metrics"] is None
    assert bad["reason"]


def test_compact_metrics_semantics_and_ignore_index() -> None:
    preds = np.array([[1, 0], [2, 1]])
    labels = np.array([[1, 9], [2, -100]])
    assert compact_metric("top1_accuracy", preds, labels) == pytest.approx(2 / 3)
    # Macro over examples: row1=1/2, row2=1/1 -> 0.75
    assert compact_metric("token_accuracy", preds, labels) == pytest.approx(0.75)

    topk_preds = np.array([[[1, 2], [9, 8]], [[2, 0], [1, 0]]])
    topk_labels = np.array([[1, 7], [2, -100]])
    assert compact_metric({"name": "topk_accuracy", "k": 2}, topk_preds, topk_labels) == pytest.approx(2 / 3)

    nll_preds = np.array([[0.5, 2.0], [1.25, -100.0]])
    assert compact_metric("token_nll", nll_preds, topk_labels) == pytest.approx(1.25)
    with pytest.raises(ValueError):
        compact_metric("top1_accuracy", preds, np.array([1, 2, 3]))
    with pytest.raises(ValueError):
        compact_metric({"name": "topk_accuracy", "k": 2}, preds, labels)


def test_preprocess_shapes_values_and_positive_nll() -> None:
    logits = torch.tensor(
        [
            [[2.0, 1.0, 0.0], [0.0, 3.0, 1.0]],
            [[0.0, 0.0, 0.0], [1.0, 0.0, 2.0]],
        ],
        dtype=torch.float32,
    )
    labels = torch.tensor([[0, 1], [2, -100]], dtype=torch.long)

    top1 = plan_metric_reduction("top1_accuracy")["preprocess"](logits, labels)
    assert top1.dtype == torch.int64
    assert top1.shape == (2, 2)
    assert top1.tolist() == [[0, 1], [0, 2]]

    topk = plan_metric_reduction({"name": "topk_accuracy", "k": 2})["preprocess"](
        logits, labels
    )
    assert topk.shape == (2, 2, 2)
    assert topk[0, 0].tolist() == [0, 1]

    nll = plan_metric_reduction("token_nll")["preprocess"](logits, labels)
    assert nll.dtype == torch.float32
    assert nll.shape == (2, 2)
    assert nll[1, 1].item() == 0.0
    # Uniform 3-class logits => NLL = log(3) for valid label.
    assert float(nll[1, 0]) == pytest.approx(float(np.log(3.0)), abs=1e-6)
    assert float(nll[0, 0]) > 0.0


def test_reference_compact_streaming_agree_with_padding_and_incomplete_batches() -> None:
    rng = np.random.default_rng(5)
    specs = [
        {"name": "top1_accuracy"},
        {"name": "topk_accuracy", "k": 3},
        {"name": "token_accuracy"},
        {"name": "token_nll"},
    ]
    for spec in specs:
        for case in range(4):
            vocab = 19 + case * 7
            batch_size = 2 + case
            lengths = [int(rng.integers(2, 8)) for _ in range(7 + case)]
            batches = []
            for start in range(0, len(lengths), batch_size):
                chunk = lengths[start : start + batch_size]
                bsz, seq = len(chunk), max(chunk)
                logits = torch.from_numpy(
                    rng.normal(size=(bsz, seq, vocab)).astype(np.float32)
                )
                labels = torch.full((bsz, seq), -100, dtype=torch.long)
                for r, length in enumerate(chunk):
                    labels[r, :length] = torch.from_numpy(
                        rng.integers(0, vocab, size=length)
                    )
                    mask = rng.random(length) < 0.25
                    mask[0] = False
                    labels[r, :length][torch.from_numpy(mask)] = -100
                batches.append((logits, labels))
            global_seq = max(logits.shape[1] for logits, _ in batches)
            ref_logits = []
            ref_labels = []
            for logits, labels in batches:
                seq = logits.shape[1]
                if seq < global_seq:
                    logits = torch.cat(
                        [
                            logits,
                            torch.zeros((logits.shape[0], global_seq - seq, vocab)),
                        ],
                        dim=1,
                    )
                    labels = torch.cat(
                        [
                            labels,
                            torch.full((labels.shape[0], global_seq - seq), -100, dtype=torch.long),
                        ],
                        dim=1,
                    )
                ref_logits.append(logits)
                ref_labels.append(labels)
            reference = reference_metric(
                spec, torch.cat(ref_logits), torch.cat(ref_labels)
            )

            plan = plan_metric_reduction(spec)
            preprocess = plan["preprocess"]
            preds_c = EvalLoopContainer(True, padding_index=-100)
            labels_c = EvalLoopContainer(True, padding_index=-100)
            stream = StreamingMetric(spec)
            for logits, labels in batches:
                preds = preprocess(logits, labels)
                preds_c.add(preds)
                labels_c.add(labels)
                stream.update(preds, labels)
            compact = compact_metric(spec, preds_c.get_arrays(), labels_c.get_arrays())
            streamed = stream.compute()
            assert abs(compact - reference) <= 1e-6
            assert abs(streamed - reference) <= 1e-6
            if spec["name"] == "token_nll":
                assert reference > 0.0
            stream.reset()
            assert stream.compute() == 0.0


def test_streaming_metric_unsupported_and_compute_metrics_bridge() -> None:
    with pytest.raises(ValueError):
        StreamingMetric(lambda predictions, labels: 0.0)
    spec = {"name": "top1_accuracy"}
    plan = plan_metric_reduction(spec)
    compute = plan["compute_metrics"]

    class EvalPred:
        predictions = np.array([[1, 2]])
        label_ids = np.array([[1, 0]])

    result = compute(EvalPred())
    assert result == {"top1_accuracy": pytest.approx(0.5)}
