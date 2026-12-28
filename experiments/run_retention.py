#!/usr/bin/env python3
"""S2: match retained prediction bytes at every accumulation boundary in 160 real containers."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from common import run_real_container, write_report  # noqa: E402

from evalfootprint.metrics import metric_layout  # noqa: E402
from evalfootprint.planner import predict_retention  # noqa: E402
from evalfootprint.schema import dataset_batches  # noqa: E402

CASES = 160
VIDEOS = ["float32", "float16", "bfloat16"]
ACCUM = [None, 1, 2, 3, 4]
BATCH_SIZES = [2, 3, 4, 5, 6]
VOCABS = [17, 31, 64, 127, 257]


def _compact_layout_for(idx: int) -> dict | None:
    kind = idx % 8
    if kind < 4:
        return None
    if kind == 4:
        return metric_layout("top1_accuracy")
    if kind == 5:
        k = 2 + (idx % 4)
        return metric_layout({"name": "topk_accuracy", "k": k})
    if kind == 6:
        return metric_layout("token_nll")
    return metric_layout("token_accuracy")


def main() -> int:
    rows: list[dict] = []
    mismatches_total = 0
    boundaries_total = 0
    errors = 0
    dtypes_seen: Counter[str] = Counter()
    layouts_seen: Counter[str] = Counter()
    concat_seen: Counter[str] = Counter()
    accum_seen: Counter[str] = Counter()

    for idx in range(CASES):
        seed = 500_000 + idx * 41 + 7
        rng = np.random.default_rng(seed)
        batch_size = BATCH_SIZES[idx % len(BATCH_SIZES)]
        full_blocks = 2 + (idx % 4)
        remainder_choices = [0, 1, 2, batch_size - 1]
        remainder = remainder_choices[idx % len(remainder_choices)]
        n_examples = batch_size * full_blocks + remainder
        if idx % 4 == 0:
            fixed = 3 + (idx % 9)
            lengths = [fixed] * n_examples
        else:
            max_len = 5 + (idx % 8)
            lengths = [
                int(rng.integers(2, max_len + 1)) for _ in range(n_examples)
            ]
        dtype = VIDEOS[idx % len(VIDEOS)]
        accumulation = ACCUM[(idx // 3) % len(ACCUM)]
        do_concat = bool(((idx // 5) % 2) == 0)
        vocab_size = VOCABS[idx % len(VOCABS)]
        layout = _compact_layout_for(idx)
        layout_name = "full_logits" if layout is None else f"compact[{layout['name']}]"
        batches = dataset_batches({"lengths": lengths}, batch_size)
        row: dict = {
            "id": f"ret-{idx:03d}",
            "seed": seed,
            "batch_size": batch_size,
            "examples": n_examples,
            "lengths": lengths,
            "num_batches": len(batches),
            "incomplete_final_batch": bool(n_examples % batch_size != 0),
            "dtype": dtype,
            "accumulation_steps": accumulation,
            "eval_do_concat_batches": do_concat,
            "vocab_size": vocab_size,
            "layout": layout_name,
            "predicted_boundaries": [],
            "observed_boundaries": [],
            "boundaries_match": False,
            "boundary_mismatches": 1,
            "error": None,
        }
        try:
            if layout is None:
                torch_dtype = getattr(torch, dtype)
                trailing: tuple[int, ...] = (vocab_size,)
            else:
                torch_dtype = getattr(torch, layout["torch_dtype"])
                trailing = tuple(layout["trailing"])
            tensor_batches = [
                torch.zeros((b.size, b.seq_len) + trailing, dtype=torch_dtype)
                for b in batches
            ]
            observed = run_real_container(tensor_batches, accumulation, do_concat)
            predicted_report = predict_retention(
                batches,
                vocab_size=vocab_size,
                dtype=dtype,
                accumulation_steps=accumulation,
                do_concat_batches=do_concat,
                compact_layout=layout,
            )
            predicted = [int(b["retained_bytes"]) for b in predicted_report["boundaries"]]
            mismatch_count = sum(
                1
                for a, b in zip(predicted, observed, strict=False)
                if a != b
            ) + abs(len(predicted) - len(observed))
            row.update(
                {
                    "predicted_boundaries": predicted,
                    "observed_boundaries": observed,
                    "boundaries_match": bool(predicted == observed),
                    "boundary_mismatches": int(mismatch_count),
                }
            )
            mismatches_total += mismatch_count
            boundaries_total += len(observed)
            dtypes_seen[dtype] += 1
            layouts_seen[layout_name] += 1
            concat_seen[str(do_concat)] += 1
            accum_seen[str(accumulation)] += 1
        except Exception as exc:  # noqa: BLE001
            errors += 1
            row["error"] = f"{type(exc).__name__}: {str(exc)[:280]}"
            mismatches_total += 1
        rows.append(row)

    report = {
        "criterion": "S2",
        "description": (
            "match retained prediction bytes at every observed accumulation boundary "
            "across 160 small real EvalLoopContainer executions"
        ),
        "threshold": {"cases": 160, "boundary_mismatches": 0},
        "retention": {
            "cases": len(rows),
            "errors": errors,
            "boundary_mismatches": mismatches_total,
            "total_boundaries": boundaries_total,
            "dtypes": dict(sorted(dtypes_seen.items())),
            "layouts": dict(sorted(layouts_seen.items())),
            "concat_modes": dict(sorted(concat_seen.items())),
            "accumulation_steps": dict(sorted(accum_seen.items())),
        },
        "rows": rows,
    }
    path = write_report("retention.json", report)
    print(
        json.dumps(report["retention"], sort_keys=True) + f"\nwrote {path}"
    )
    return 0 if len(rows) == CASES and errors == 0 and mismatches_total == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
