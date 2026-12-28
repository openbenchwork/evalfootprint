"""Shared helpers for EvalFootprint evidence scripts."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers.trainer_pt_utils import EvalLoopContainer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evalfootprint import SCOPE, SCOPE_NOTE  # noqa: E402

REPORTS = ROOT / "reports"


def write_report(name: str, payload: dict[str, Any]) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    scoped = dict(payload)
    if "scope" in scoped and scoped["scope"] != SCOPE:
        raise ValueError(f"report {name} has wrong scope {scoped['scope']!r}")
    scoped["scope"] = SCOPE
    scoped.setdefault("scope_note", SCOPE_NOTE)
    path = REPORTS / name
    path.write_text(json.dumps(scoped, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def actual_retained_bytes(obj: Any) -> int:
    if obj is None:
        return 0
    if torch.is_tensor(obj):
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, dict):
        return sum(actual_retained_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(actual_retained_bytes(v) for v in obj)
    return 0


def container_retained_bytes(container: EvalLoopContainer) -> int:
    return actual_retained_bytes(container.tensors) + actual_retained_bytes(container.arrays)


def run_real_container(
    tensor_batches: list[torch.Tensor],
    accumulation_steps: int | None,
    do_concat_batches: bool,
) -> list[int]:
    """Mirror Trainer's EvalLoopContainer usage and measure observed boundaries."""
    container = EvalLoopContainer(
        do_nested_concat=do_concat_batches, padding_index=-100
    )
    observed: list[int] = []
    for step, logits in enumerate(tensor_batches, start=1):
        container.add(logits)
        if accumulation_steps is not None and step % accumulation_steps == 0:
            container.to_cpu_and_numpy()
            observed.append(container_retained_bytes(container))
    if container.tensors is not None:
        container.get_arrays()
        observed.append(container_retained_bytes(container))
    else:
        container.get_arrays()
    return observed


def dtype_torch(name: str) -> torch.dtype:
    return getattr(torch, name)


def make_example_batches(
    lengths: list[int], batch_size: int
) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for start in range(0, len(lengths), batch_size):
        chunk = lengths[start : start + batch_size]
        out.append((len(chunk), max(chunk)))
    return out


__all__ = [
    "actual_retained_bytes",
    "container_retained_bytes",
    "dtype_torch",
    "make_example_batches",
    "run_real_container",
    "write_report",
]
