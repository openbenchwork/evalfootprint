"""Exact arithmetic predictors for EvalLoopContainer prediction retention."""

from __future__ import annotations

from typing import Any

from .metrics import metric_layout, plan_metric_reduction
from .schema import (
    DTYPE_INFO,
    SCOPE,
    SCOPE_NOTE,
    BatchSpec,
    ConfigError,
    parse_plan_config,
    total_examples,
)


def _normalize_batches(batches: list[Any]) -> list[BatchSpec]:
    out: list[BatchSpec] = []
    for i, entry in enumerate(batches):
        if isinstance(entry, BatchSpec):
            out.append(entry)
        elif isinstance(entry, dict):
            size = entry.get("size")
            seq_len = entry.get("seq_len")
            if (
                isinstance(size, bool)
                or not isinstance(size, int)
                or size <= 0
                or isinstance(seq_len, bool)
                or not isinstance(seq_len, int)
                or seq_len <= 0
            ):
                raise ConfigError(f"batch {i} needs positive integer size/seq_len")
            out.append(BatchSpec(size=size, seq_len=seq_len))
        else:
            raise ConfigError(f"batch {i} must be BatchSpec or dict")
    return out


def predict_retention(
    batches: list[Any],
    *,
    vocab_size: int,
    dtype: str = "float32",
    accumulation_steps: int | None = None,
    do_concat_batches: bool = True,
    batch_eval_metrics: bool = False,
    compact_layout: dict[str, Any] | None = None,
    layout_name: str | None = None,
) -> dict[str, Any]:
    """Predict retained prediction bytes after every accumulation flush.

    Mirrors Transformers 5.10.1 ``EvalLoopContainer`` behavior: on each flush
    (at ``eval_accumulation_steps`` boundaries and for any final remainder),
    pending tensors are converted to NumPy arrays and either concatenated with
    second-dimension padding (``do_nested_concat=True``) or kept as a list.
    Byte counts reflect retained prediction storage only.
    """
    batch_list = _normalize_batches(batches)
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ConfigError("vocab_size must be a positive integer")
    if accumulation_steps is not None:
        if (
            isinstance(accumulation_steps, bool)
            or not isinstance(accumulation_steps, int)
            or accumulation_steps <= 0
        ):
            raise ConfigError("accumulation_steps must be None or a positive integer")
    if not isinstance(do_concat_batches, bool) or not isinstance(batch_eval_metrics, bool):
        raise ConfigError("do_concat_batches and batch_eval_metrics must be bools")

    if compact_layout is not None:
        if accumulation_steps is not None and "trailing" not in compact_layout:
            raise ConfigError("invalid compact layout")
        trailing = tuple(int(x) for x in compact_layout.get("trailing", ()))
        tensor_bytes = int(compact_layout["tensor_bytes"])
        numpy_bytes = int(compact_layout["numpy_bytes"])
        torch_dtype = str(compact_layout.get("torch_dtype", "int64"))
        effective_layout_name = layout_name or str(compact_layout.get("name", "compact"))
    else:
        if dtype not in DTYPE_INFO:
            raise ConfigError(f"unsupported dtype {dtype!r}")
        info = DTYPE_INFO[dtype]
        trailing = (int(vocab_size),)
        tensor_bytes = int(info["tensor_bytes"])
        numpy_bytes = int(info["numpy_bytes"])
        torch_dtype = str(info["torch"])
        effective_layout_name = layout_name or f"full_logits[{dtype}]"

    trailing_elems = 1
    for dim in trailing:
        trailing_elems *= dim
    tensor_elems = trailing_elems * tensor_bytes
    numpy_elems = trailing_elems * numpy_bytes

    boundaries: list[dict[str, Any]] = []
    mode = "concat_csv" if do_concat_batches else "list_of_arrays"
    if batch_eval_metrics:
        mode = "batch_eval_metrics_no_cumulative_predictions"
        return {
            "scope": SCOPE,
            "scope_note": SCOPE_NOTE,
            "layout": effective_layout_name,
            "trailing_shape": list(trailing),
            "tensor_element_bytes": tensor_elems,
            "numpy_element_bytes": numpy_elems,
            "batches": len(batch_list),
            "boundaries": [],
            "boundary_count": 0,
            "final_retained_bytes": 0,
            "max_retained_bytes": 0,
            "mode": mode,
            "cumulative_predictions": False,
        }

    if do_concat_batches:
        tensors_rows = 0
        tensors_seq = 0
        arrays_rows = 0
        arrays_seq = 0
        for idx, batch in enumerate(batch_list, start=1):
            if tensors_rows == 0:
                tensors_rows = batch.size
                tensors_seq = batch.seq_len
            else:
                tensors_rows += batch.size
                tensors_seq = max(tensors_seq, batch.seq_len)
            if accumulation_steps is not None and idx % accumulation_steps == 0:
                if tensors_rows > 0:
                    if arrays_rows == 0:
                        arrays_rows = tensors_rows
                        arrays_seq = tensors_seq
                    else:
                        arrays_rows += tensors_rows
                        arrays_seq = max(arrays_seq, tensors_seq)
                    tensors_rows = 0
                    tensors_seq = 0
                    boundaries.append(
                        {
                            "after_batch": idx,
                            "retained_examples": arrays_rows,
                            "retained_seq_len": arrays_seq,
                            "retained_bytes": int(arrays_rows * arrays_seq * numpy_elems),
                        }
                    )
        if tensors_rows > 0:
            if arrays_rows == 0:
                arrays_rows = tensors_rows
                arrays_seq = tensors_seq
            else:
                arrays_rows += tensors_rows
                arrays_seq = max(arrays_seq, tensors_seq)
            boundaries.append(
                {
                    "after_batch": len(batch_list),
                    "retained_examples": arrays_rows,
                    "retained_seq_len": arrays_seq,
                    "retained_bytes": int(arrays_rows * arrays_seq * numpy_elems),
                }
            )
    else:
        arrays: list[tuple[int, int]] = []
        pending: list[tuple[int, int]] = []
        for idx, batch in enumerate(batch_list, start=1):
            pending.append((batch.size, batch.seq_len))
            if accumulation_steps is not None and idx % accumulation_steps == 0:
                arrays.extend(pending)
                pending = []
                retained = int(sum(rows * seq for rows, seq in arrays) * numpy_elems)
                boundaries.append(
                    {
                        "after_batch": idx,
                        "retained_batches": len(arrays),
                        "retained_bytes": retained,
                    }
                )
        if pending:
            arrays.extend(pending)
            pending = []
            retained = int(sum(rows * seq for rows, seq in arrays) * numpy_elems)
            boundaries.append(
                {
                    "after_batch": len(batch_list),
                    "retained_batches": len(arrays),
                    "retained_bytes": retained,
                }
            )

    final_bytes = int(boundaries[-1]["retained_bytes"]) if boundaries else 0
    max_bytes = max((int(b["retained_bytes"]) for b in boundaries), default=0)
    return {
        "scope": SCOPE,
        "scope_note": SCOPE_NOTE,
        "layout": effective_layout_name,
        "trailing_shape": list(trailing),
        "torch_dtype": torch_dtype,
        "tensor_element_bytes": tensor_elems,
        "numpy_element_bytes": numpy_elems,
        "batches": len(batch_list),
        "boundaries": boundaries,
        "boundary_count": len(boundaries),
        "final_retained_bytes": final_bytes,
        "max_retained_bytes": max_bytes,
        "mode": mode,
        "cumulative_predictions": True,
    }


def plan_evaluation(
    config: dict[str, Any], *, budget_bytes: int | None = None
) -> dict[str, Any]:
    """Parse a config, predict full-logit retention, and optionally compact plan."""
    parsed = parse_plan_config(config)
    args = parsed["training_args"]
    batches = parsed["batches"]
    full = predict_retention(
        batches,
        vocab_size=parsed["vocab_size"],
        dtype=parsed["dtype"],
        accumulation_steps=args["eval_accumulation_steps"],
        do_concat_batches=args["eval_do_concat_batches"],
        batch_eval_metrics=args["batch_eval_metrics"],
    )
    result: dict[str, Any] = {
        "scope": SCOPE,
        "scope_note": SCOPE_NOTE,
        "training_args": args,
        "vocab_size": parsed["vocab_size"],
        "dtype": parsed["dtype"],
        "examples": total_examples(batches),
        "batches": len(batches),
        "logits_retention": full,
        "budget": None,
        "metric_optimization": None,
    }
    if budget_bytes is not None:
        limit = int(budget_bytes)
        exceeded = None
        for boundary in full["boundaries"]:
            if int(boundary["retained_bytes"]) > limit:
                exceeded = boundary
                break
        result["budget"] = {
            "limit_bytes": limit,
            "exceeded": exceeded is not None,
            "first_exceeded": exceeded,
            "scope": SCOPE,
        }
    metric_spec = parsed.get("metric")
    if metric_spec is not None:
        plan = plan_metric_reduction(metric_spec)
        if not plan["supported"]:
            result["metric_optimization"] = {
                "supported": False,
                "abstain": True,
                "reason": plan["reason"],
                "scope": SCOPE,
            }
        else:
            layout = metric_layout(plan["spec"])
            compact = predict_retention(
                batches,
                vocab_size=parsed["vocab_size"],
                dtype=parsed["dtype"],
                accumulation_steps=args["eval_accumulation_steps"],
                do_concat_batches=args["eval_do_concat_batches"],
                batch_eval_metrics=args["batch_eval_metrics"],
                compact_layout=layout,
                layout_name=f"compact[{plan['spec']['name']}]",
            )
            base_list = [int(b["retained_bytes"]) for b in full["boundaries"]]
            compact_list = [int(b["retained_bytes"]) for b in compact["boundaries"]]
            reductions = []
            if base_list and len(base_list) == len(compact_list):
                for base, comp in zip(base_list, compact_list, strict=True):
                    if base <= 0:
                        continue
                    reductions.append(1.0 - comp / base)
            min_reduction = min(reductions) if reductions else None
            result["metric_optimization"] = {
                "supported": True,
                "abstain": False,
                "reason": None,
                "spec": plan["spec"],
                "layout": layout,
                "baseline_boundaries": base_list,
                "optimized_boundaries": compact_list,
                "min_reduction": min_reduction,
                "reduced_95": bool(
                    min_reduction is not None and min_reduction >= 0.95
                ),
                "compact_retention": compact,
                "scope": SCOPE,
            }
    return result


__all__ = ["plan_evaluation", "predict_retention"]
