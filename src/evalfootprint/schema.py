"""Configuration parsing, batch schedules, dtype sizing and published reference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Published Transformers Trainer support report allocation: (examples, seq, vocab) float32.
PUBLISHED_SHAPE: tuple[int, int, int] = (22162, 36, 50265)
PUBLISHED_DTYPE = "float32"
PUBLISHED_BYTES = 160_412_101_920

SCOPE = "prediction_storage_only"
SCOPE_NOTE = (
    "Estimates retained prediction storage only; not a total GPU/CPU memory guarantee."
)

DTYPE_INFO: dict[str, dict[str, Any]] = {
    "float32": {"torch": "float32", "tensor_bytes": 4, "numpy_bytes": 4},
    "float16": {"torch": "float16", "tensor_bytes": 2, "numpy_bytes": 2},
    "bfloat16": {"torch": "bfloat16", "tensor_bytes": 2, "numpy_bytes": 4},
}

COMPACT_DTYPE_INFO: dict[str, dict[str, Any]] = {
    "int64": {"torch": "int64", "tensor_bytes": 8, "numpy_bytes": 8},
    "float32": {"torch": "float32", "tensor_bytes": 4, "numpy_bytes": 4},
}


class ConfigError(ValueError):
    """Raised when an EvalFootprint configuration is malformed."""


@dataclass(frozen=True)
class BatchSpec:
    size: int
    seq_len: int

    def to_dict(self) -> dict[str, int]:
        return {"size": int(self.size), "seq_len": int(self.seq_len)}


def allocation_bytes(shape: tuple[int, ...] | list[int], dtype: str = "float32") -> int:
    """Exact dense logits byte count for ``shape`` and dtype."""
    if dtype not in DTYPE_INFO:
        raise ConfigError(f"unsupported dtype {dtype!r}; choose from {sorted(DTYPE_INFO)}")
    total = 1
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ConfigError(f"shape dimensions must be positive integers: {shape!r}")
        total *= dim
    return int(total * int(DTYPE_INFO[dtype]["tensor_bytes"]))


def published_reference() -> dict[str, Any]:
    computed = allocation_bytes(PUBLISHED_SHAPE, PUBLISHED_DTYPE)
    if computed != PUBLISHED_BYTES:
        raise AssertionError(f"published reference mismatch: {computed} != {PUBLISHED_BYTES}")
    return {
        "scope": SCOPE,
        "scope_note": SCOPE_NOTE,
        "shape": list(PUBLISHED_SHAPE),
        "dtype": PUBLISHED_DTYPE,
        "element_bytes": DTYPE_INFO[PUBLISHED_DTYPE]["tensor_bytes"],
        "formula": "examples * sequence_length * vocabulary_size * dtype_bytes",
        "reference_bytes": computed,
        "gib": computed / (1024**3),
        "source": (
            "Hugging Face forum Trainer evaluation OOM report: attempted float32 "
            "allocation with shape (22162, 36, 50265)"
        ),
    }


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"{name} must be a positive integer")
    return int(value)


def normalize_training_args(raw: dict[str, Any] | None) -> dict[str, Any]:
    raw = dict(raw or {})
    if "eval_batch_size" in raw:
        batch_size = _positive_int(raw["eval_batch_size"], "eval_batch_size")
    elif "per_device_eval_batch_size" in raw:
        batch_size = _positive_int(
            raw["per_device_eval_batch_size"], "per_device_eval_batch_size"
        )
    else:
        batch_size = 8
    acc = raw.get("eval_accumulation_steps")
    if acc is not None:
        acc = _positive_int(acc, "eval_accumulation_steps")
    do_concat = raw.get("eval_do_concat_batches", True)
    if not isinstance(do_concat, bool):
        raise ConfigError("eval_do_concat_batches must be a bool")
    batch_eval = raw.get("batch_eval_metrics", False)
    if not isinstance(batch_eval, bool):
        raise ConfigError("batch_eval_metrics must be a bool")
    return {
        "eval_batch_size": batch_size,
        "eval_accumulation_steps": acc,
        "eval_do_concat_batches": do_concat,
        "batch_eval_metrics": batch_eval,
    }


def _batches_from_lengths(lengths: list[Any], batch_size: int) -> list[BatchSpec]:
    if not lengths:
        raise ConfigError("dataset lengths must not be empty")
    clean: list[int] = []
    for i, value in enumerate(lengths):
        clean.append(_positive_int(value, f"lengths[{i}]"))
    batches: list[BatchSpec] = []
    for start in range(0, len(clean), batch_size):
        chunk = clean[start : start + batch_size]
        batches.append(BatchSpec(size=len(chunk), seq_len=max(chunk)))
    return batches


def _batches_from_histogram(histogram: Any, batch_size: int) -> list[BatchSpec]:
    pairs: list[tuple[int, int]] = []
    if isinstance(histogram, dict):
        for key, count in histogram.items():
            pairs.append((_positive_int(int(key), "histogram length"), _positive_int(count, "count")))
    elif isinstance(histogram, list):
        for entry in histogram:
            if not isinstance(entry, dict):
                raise ConfigError("histogram entries must be dicts with length/count")
            pairs.append(
                (
                    _positive_int(entry.get("length"), "histogram length"),
                    _positive_int(entry.get("count"), "histogram count"),
                )
            )
    else:
        raise ConfigError("dataset.histogram must be a dict or list of {length,count}")
    if not pairs:
        raise ConfigError("dataset.histogram must not be empty")
    lengths: list[int] = []
    for length, count in sorted(pairs, key=lambda x: x[0]):
        lengths.extend([length] * count)
    return _batches_from_lengths(lengths, batch_size)


def dataset_batches(dataset: dict[str, Any], batch_size: int) -> list[BatchSpec]:
    if not isinstance(dataset, dict):
        raise ConfigError("dataset must be an object")
    if "batches" in dataset:
        raw_batches = dataset["batches"]
        if not isinstance(raw_batches, list) or not raw_batches:
            raise ConfigError("dataset.batches must be a nonempty list")
        out = []
        for i, entry in enumerate(raw_batches):
            if not isinstance(entry, dict):
                raise ConfigError(f"dataset.batches[{i}] must be an object")
            out.append(
                BatchSpec(
                    size=_positive_int(entry.get("size"), f"batches[{i}].size"),
                    seq_len=_positive_int(entry.get("seq_len"), f"batches[{i}].seq_len"),
                )
            )
        return out
    if "lengths" in dataset:
        return _batches_from_lengths(dataset["lengths"], batch_size)
    if "histogram" in dataset:
        return _batches_from_histogram(dataset["histogram"], batch_size)
    raise ConfigError("dataset requires one of lengths, histogram, or batches")


def parse_plan_config(config: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(config, dict):
        raise ConfigError("config must be a JSON object")
    training_args = normalize_training_args(config.get("training_args", config))
    dataset = config.get("dataset")
    if dataset is None:
        raise ConfigError("config.dataset is required")
    batches = dataset_batches(dataset, training_args["eval_batch_size"])
    output = config.get("output", {})
    if not isinstance(output, dict):
        raise ConfigError("config.output must be an object")
    vocab_size = _positive_int(output.get("vocab_size"), "output.vocab_size")
    dtype = str(output.get("dtype", "float32"))
    if dtype not in DTYPE_INFO:
        raise ConfigError(f"unsupported output dtype {dtype!r}")
    return {
        "training_args": training_args,
        "batches": batches,
        "vocab_size": vocab_size,
        "dtype": dtype,
        "metric": config.get("metric"),
    }


def total_examples(batches: list[BatchSpec]) -> int:
    return int(sum(b.size for b in batches))


def max_seq_len(batches: list[BatchSpec]) -> int:
    return int(max((b.seq_len for b in batches), default=0))


def format_bytes(n: int) -> str:
    if n >= 1024**3:
        return f"{n / 1024**3:.2f} GiB"
    if n >= 1024**2:
        return f"{n / 1024**2:.2f} MiB"
    if n >= 1024:
        return f"{n / 1024:.2f} KiB"
    return f"{n} B"


__all__ = [
    "BatchSpec",
    "COMPACT_DTYPE_INFO",
    "ConfigError",
    "DTYPE_INFO",
    "PUBLISHED_BYTES",
    "PUBLISHED_DTYPE",
    "PUBLISHED_SHAPE",
    "SCOPE",
    "SCOPE_NOTE",
    "allocation_bytes",
    "dataset_batches",
    "format_bytes",
    "max_seq_len",
    "normalize_training_args",
    "parse_plan_config",
    "published_reference",
    "total_examples",
]
