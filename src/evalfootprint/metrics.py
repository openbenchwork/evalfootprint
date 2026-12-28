"""Supported metric reductions, compact metrics, and streaming accumulators."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .schema import COMPACT_DTYPE_INFO

SUPPORTED_METRICS: tuple[str, ...] = (
    "top1_accuracy",
    "topk_accuracy",
    "token_accuracy",
    "token_nll",
)
DEFAULT_IGNORE_INDEX = -100


def normalize_metric_spec(spec: Any) -> tuple[bool, dict[str, Any] | None, str | None]:
    """Validate a declarative metric spec. Arbitrary callables/keys are unsupported."""
    if isinstance(spec, str):
        if spec in ("top1_accuracy", "token_accuracy", "token_nll"):
            return True, {"name": spec, "ignore_index": DEFAULT_IGNORE_INDEX}, None
        if spec == "topk_accuracy":
            return False, None, "topk_accuracy requires an explicit positive integer k"
        return False, None, f"unknown metric {spec!r}"
    if not isinstance(spec, dict):
        return False, None, "metric must be a declarative dict or supported name string"
    name = spec.get("name")
    if name not in SUPPORTED_METRICS:
        return False, None, f"unsupported metric name {name!r}"
    allowed = {"name", "ignore_index"}
    if name == "topk_accuracy":
        allowed.add("k")
    extra = set(spec) - allowed
    if extra:
        return False, None, f"unsupported metric options: {sorted(extra)}"
    ignore = spec.get("ignore_index", DEFAULT_IGNORE_INDEX)
    if isinstance(ignore, bool) or not isinstance(ignore, int):
        return False, None, "ignore_index must be an integer"
    if ignore != DEFAULT_IGNORE_INDEX:
        return (
            False,
            None,
            "only ignore_index=-100 is supported because EvalLoopContainer pads "
            "with -100",
        )
    normalized: dict[str, Any] = {"name": name, "ignore_index": ignore}
    if name == "topk_accuracy":
        k = spec.get("k")
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            return False, None, "topk_accuracy requires a positive integer k"
        normalized["k"] = int(k)
    return True, normalized, None


def metric_layout(spec: Any) -> dict[str, Any]:
    """Compact prediction layout used by the recommended preprocess function."""
    ok, normalized, reason = normalize_metric_spec(spec)
    if not ok or normalized is None:
        raise ValueError(reason or "unsupported metric")
    name = normalized["name"]
    if name in ("top1_accuracy", "token_accuracy"):
        info = COMPACT_DTYPE_INFO["int64"]
        trailing: tuple[int, ...] = ()
    elif name == "topk_accuracy":
        info = COMPACT_DTYPE_INFO["int64"]
        trailing = (int(normalized["k"]),)
    else:
        info = COMPACT_DTYPE_INFO["float32"]
        trailing = ()
    return {
        "name": name,
        "spec": normalized,
        "trailing": trailing,
        "tensor_bytes": int(info["tensor_bytes"]),
        "numpy_bytes": int(info["numpy_bytes"]),
        "torch_dtype": info["torch"],
    }


def _to_numpy(value: Any) -> np.ndarray:
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _valid_rows_shape(labels: np.ndarray, predictions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if labels.ndim == 1:
        rows = 1
        width = labels.shape[0]
    else:
        width = labels.shape[-1]
        rows = int(np.prod(labels.shape[:-1]))
    if labels.size != rows * width:
        raise ValueError("invalid labels shape")
    lab = labels.reshape(rows, width)
    pred = predictions.reshape(rows, width)
    return pred, lab


def compact_metric(spec: Any, predictions: Any, labels: Any) -> float:
    """Compute a supported metric from compact predictions + labels (numpy/torch)."""
    ok, normalized, reason = normalize_metric_spec(spec)
    if not ok or normalized is None:
        raise ValueError(reason or "unsupported metric")
    name = normalized["name"]
    ignore = int(normalized["ignore_index"])
    preds = _to_numpy(predictions)
    labs = _to_numpy(labels)
    if name in ("top1_accuracy", "token_accuracy"):
        if preds.shape != labs.shape:
            raise ValueError(
                f"{name} expects predictions/labels same shape, got {preds.shape} vs {labs.shape}"
            )
        valid = labs != ignore
        if not bool(valid.any()):
            return 0.0
        if name == "top1_accuracy":
            return float(np.mean(preds[valid] == labs[valid]))
        p2, l2 = _valid_rows_shape(labs, preds)
        v2 = l2 != ignore
        row_valid = v2.sum(axis=1)
        row_correct = ((p2 == l2) & v2).sum(axis=1)
        has = row_valid > 0
        if not bool(has.any()):
            return 0.0
        return float(np.mean(row_correct[has] / row_valid[has]))
    if name == "topk_accuracy":
        if preds.ndim != labs.ndim + 1 or preds.shape[:-1] != labs.shape:
            raise ValueError(
                f"topk_accuracy expects predictions shape labels+(k,), got "
                f"{preds.shape} vs labels {labs.shape}"
            )
        valid = labs != ignore
        if not bool(valid.any()):
            return 0.0
        matches = np.any(preds == labs[..., None], axis=-1)
        return float(np.mean(matches[valid]))
    # token_nll
    if preds.shape != labs.shape:
        raise ValueError(
            f"token_nll expects predictions/labels same shape, got {preds.shape} vs {labs.shape}"
        )
    valid = labs != ignore
    if not bool(valid.any()):
        return 0.0
    return float(np.mean(preds[valid].astype(np.float64)))


def _as_tensor_logits(logits: Any) -> torch.Tensor:
    if torch.is_tensor(logits):
        return logits
    return torch.as_tensor(np.asarray(logits))


def _as_long_labels(labels: Any) -> torch.Tensor:
    if torch.is_tensor(labels):
        return labels.detach().to(torch.long)
    return torch.as_tensor(np.asarray(labels), dtype=torch.long)


def _build_preprocess(normalized: dict[str, Any]):
    name = normalized["name"]
    ignore = int(normalized["ignore_index"])

    if name in ("top1_accuracy", "token_accuracy"):

        def preprocess(logits: Any, labels: Any = None) -> torch.Tensor:
            logits_t = _as_tensor_logits(logits)
            return logits_t.argmax(dim=-1).to(torch.int64)

        return preprocess
    if name == "topk_accuracy":
        k = int(normalized["k"])

        def preprocess(logits: Any, labels: Any = None) -> torch.Tensor:
            logits_t = _as_tensor_logits(logits)
            return torch.topk(logits_t, k=k, dim=-1).indices.to(torch.int64)

        return preprocess

    def preprocess(logits: Any, labels: Any) -> torch.Tensor:
        logits_t = _as_tensor_logits(logits)
        if labels is None:
            raise ValueError("token_nll preprocess requires labels")
        labels_t = _as_long_labels(labels)
        vocab = int(logits_t.shape[-1])
        safe = labels_t.clamp(min=0, max=vocab - 1)
        log_probs = torch.log_softmax(logits_t.to(torch.float64), dim=-1)
        gathered = log_probs.gather(-1, safe.unsqueeze(-1)).squeeze(-1)
        nll = (-gathered).masked_fill(labels_t == ignore, 0.0)
        return nll.to(torch.float32)

    return preprocess


def make_preprocess_logits_for_metrics(spec: Any):
    ok, normalized, reason = normalize_metric_spec(spec)
    if not ok or normalized is None:
        raise ValueError(reason or "unsupported metric")
    return _build_preprocess(normalized)


def make_compact_compute_metrics(spec: Any):
    ok, normalized, reason = normalize_metric_spec(spec)
    if not ok or normalized is None:
        raise ValueError(reason or "unsupported metric")
    name = normalized["name"]

    def compute_metrics(eval_pred: Any) -> dict[str, float]:
        if hasattr(eval_pred, "predictions"):
            predictions = eval_pred.predictions
            labels = eval_pred.label_ids
        else:
            predictions, labels = eval_pred[0], eval_pred[1]
        return {name: compact_metric(normalized, predictions, labels)}

    return compute_metrics


class StreamingMetric:
    """Bounded-memory accumulator for one supported metric."""

    def __init__(self, spec: Any) -> None:
        ok, normalized, reason = normalize_metric_spec(spec)
        if not ok or normalized is None:
            raise ValueError(reason or "unsupported metric")
        self.spec: dict[str, Any] = normalized
        self.name: str = normalized["name"]
        self.ignore_index: int = int(normalized["ignore_index"])
        self.reset()

    def reset(self) -> StreamingMetric:
        self.total_tokens = 0
        self.correct_tokens = 0
        self.row_count = 0
        self.row_acc_sum = 0.0
        self.nll_sum = 0.0
        return self

    def update(self, predictions: Any, labels: Any) -> StreamingMetric:
        preds = _to_numpy(predictions)
        labs = _to_numpy(labels)
        valid = labs != self.ignore_index
        if self.name in ("top1_accuracy", "token_accuracy"):
            if preds.shape != labs.shape:
                raise ValueError(
                    f"{self.name} expects equal shapes, got {preds.shape} vs {labs.shape}"
                )
            if self.name == "top1_accuracy":
                self.total_tokens += int(valid.sum())
                self.correct_tokens += int(np.sum((preds == labs) & valid))
            else:
                p2, l2 = _valid_rows_shape(labs, preds)
                v2 = l2 != self.ignore_index
                row_valid = v2.sum(axis=1)
                row_correct = ((p2 == l2) & v2).sum(axis=1)
                has = row_valid > 0
                self.row_count += int(has.sum())
                if bool(has.any()):
                    self.row_acc_sum += float(np.sum(row_correct[has] / row_valid[has]))
            return self
        if self.name == "topk_accuracy":
            if preds.ndim != labs.ndim + 1 or preds.shape[:-1] != labs.shape:
                raise ValueError(
                    f"topk_accuracy shape mismatch: {preds.shape} vs {labs.shape}"
                )
            matches = np.any(preds == labs[..., None], axis=-1)
            self.total_tokens += int(valid.sum())
            self.correct_tokens += int(np.sum(matches & valid))
            return self
        if preds.shape != labs.shape:
            raise ValueError(f"token_nll shape mismatch: {preds.shape} vs {labs.shape}")
        self.total_tokens += int(valid.sum())
        if bool(valid.any()):
            self.nll_sum += float(np.sum(preds[valid].astype(np.float64)))
        return self

    def compute(self) -> float:
        if self.name in ("top1_accuracy", "topk_accuracy"):
            return self.correct_tokens / self.total_tokens if self.total_tokens else 0.0
        if self.name == "token_accuracy":
            return self.row_acc_sum / self.row_count if self.row_count else 0.0
        return self.nll_sum / self.total_tokens if self.total_tokens else 0.0


def make_streaming_compute_metrics(spec: Any):
    accumulator = StreamingMetric(spec)
    name = accumulator.name

    def compute_metrics(eval_pred: Any, compute_result: bool = False) -> dict[str, float]:
        if hasattr(eval_pred, "predictions"):
            predictions = eval_pred.predictions
            labels = eval_pred.label_ids
        else:
            predictions, labels = eval_pred[0], eval_pred[1]
        accumulator.update(predictions, labels)
        if compute_result:
            value = accumulator.compute()
            accumulator.reset()
            return {name: value}
        return {}

    return compute_metrics


def reference_metric(spec: Any, logits: Any, labels: Any) -> float:
    """Compute metric from full vocab logits; used as independent numerical oracle."""
    ok, normalized, reason = normalize_metric_spec(spec)
    if not ok or normalized is None:
        raise ValueError(reason or "unsupported metric")
    name = normalized["name"]
    ignore = int(normalized["ignore_index"])
    logits_t = _as_tensor_logits(logits)
    labels_t = _as_long_labels(labels)
    if name in ("top1_accuracy", "token_accuracy"):
        preds = logits_t.argmax(dim=-1)
        return compact_metric(normalized, preds, labels_t)
    if name == "topk_accuracy":
        k = int(normalized["k"])
        preds = torch.topk(logits_t, k=k, dim=-1).indices
        return compact_metric(normalized, preds, labels_t)
    valid = labels_t != ignore
    vocab = int(logits_t.shape[-1])
    safe = labels_t.clamp(min=0, max=vocab - 1)
    log_probs = torch.log_softmax(logits_t.to(torch.float64), dim=-1)
    gathered = log_probs.gather(-1, safe.unsqueeze(-1)).squeeze(-1)
    if not bool(valid.any()):
        return 0.0
    return float((-gathered[valid]).mean().item())


def stable_spec_summary(value: Any) -> str:
    """Deterministic, address-free summary of arbitrary metric specs."""
    if isinstance(value, dict):
        items = sorted(value.items(), key=lambda kv: stable_spec_summary(kv[0]))
        return "{" + ", ".join(
            f"{stable_spec_summary(k)}: {stable_spec_summary(v)}" for k, v in items
        ) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(stable_spec_summary(v) for v in value) + "]"
    if isinstance(value, tuple):
        inner = ", ".join(stable_spec_summary(v) for v in value)
        return "(" + inner + ("," if len(value) == 1 else "") + ")"
    if isinstance(value, (set, frozenset)):
        return "{" + ", ".join(sorted(stable_spec_summary(v) for v in value)) + "}"
    if value is None or isinstance(value, (str, int, float, bool)):
        return repr(value)
    if isinstance(value, type):
        return f"<class {value.__module__}.{value.__qualname__}>"
    if callable(value):
        module = getattr(value, "__module__", None)
        qual = getattr(value, "__qualname__", None) or getattr(value, "__name__", None)
        if module or qual:
            return f"<callable {module}.{qual}>"
        return f"<callable {type(value).__module__}.{type(value).__qualname__}>"
    return f"<{type(value).__module__}.{type(value).__qualname__}>"


def plan_metric_reduction(spec: Any) -> dict[str, Any]:
    """Return compact preprocess/compute helpers, or explicitly abstain.

    Unsupported arbitrary metric implementations yield ``supported=False``,
    ``abstain=True`` and no callable recommendations.
    """
    ok, normalized, reason = normalize_metric_spec(spec)
    if not ok or normalized is None:
        return {
            "supported": False,
            "abstain": True,
            "reason": reason,
            "spec": None,
            "raw_spec": stable_spec_summary(spec)[:200],
            "layout": None,
            "preprocess": None,
            "compute_metrics": None,
            "streaming_compute_metrics": None,
        }
    layout = metric_layout(normalized)
    return {
        "supported": True,
        "abstain": False,
        "reason": None,
        "spec": normalized,
        "layout": layout,
        "preprocess": _build_preprocess(normalized),
        "compute_metrics": make_compact_compute_metrics(normalized),
        "streaming_compute_metrics": make_streaming_compute_metrics(normalized),
    }


__all__ = [
    "DEFAULT_IGNORE_INDEX",
    "SUPPORTED_METRICS",
    "StreamingMetric",
    "compact_metric",
    "make_compact_compute_metrics",
    "make_preprocess_logits_for_metrics",
    "make_streaming_compute_metrics",
    "metric_layout",
    "normalize_metric_spec",
    "plan_metric_reduction",
    "reference_metric",
]
