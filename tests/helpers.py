"""Shared test fixtures: parameterless Trainer model/dataset and container helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import PretrainedConfig, PreTrainedModel
from transformers.trainer_pt_utils import EvalLoopContainer


class TinyConfig(PretrainedConfig):
    model_type = "evalfootprint_tiny_parameterless"

    def __init__(self, vocab_size: int = 31, **kwargs: Any) -> None:
        self.vocab_size = int(vocab_size)
        super().__init__(**kwargs)


class ParameterlessLM(PreTrainedModel):
    """Deterministic tiny causal LM with zero learned parameters."""

    config_class = TinyConfig
    main_input_name = "input_ids"

    def __init__(self, config: TinyConfig) -> None:
        super().__init__(config)
        self.vocab_size = int(config.vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        assert input_ids is not None
        _batch, seq = input_ids.shape
        vocab = self.vocab_size
        ids = input_ids.to(torch.float32).unsqueeze(-1)
        values = torch.arange(vocab, dtype=torch.float32).view(1, 1, vocab)
        pos = torch.arange(seq, dtype=torch.float32).view(1, seq, 1)
        logits = torch.cos((ids + 1.0) * (values + 1.0) * 0.013 + pos * 0.07).to(
            torch.float32
        )
        loss = None
        if labels is not None:
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, vocab), labels.reshape(-1), ignore_index=-100
            )
        return {"loss": loss, "logits": logits}


class TinyDataset(Dataset):
    def __init__(self, n: int = 7, vocab: int = 31) -> None:
        self.items = []
        for i in range(n):
            length = 3 + (i % 4)
            ids = [(i * 3 + j) % vocab for j in range(length)]
            labels = [-100 if (j == 0 and i % 2) else token for j, token in enumerate(ids)]
            self.items.append(
                {
                    "input_ids": torch.tensor(ids, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.items[idx]


def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    max_len = max(int(x["input_ids"].shape[0]) for x in batch)
    ids = torch.full((len(batch), max_len), 0, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, item in enumerate(batch):
        length = int(item["input_ids"].shape[0])
        ids[i, :length] = item["input_ids"]
        labels[i, :length] = item["labels"]
    return {"input_ids": ids, "labels": labels}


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


def observed_container_boundaries(
    tensor_batches: list[torch.Tensor],
    accumulation_steps: int | None,
    do_concat_batches: bool,
) -> list[int]:
    container = EvalLoopContainer(do_nested_concat=do_concat_batches, padding_index=-100)
    observed: list[int] = []
    for step, tensor in enumerate(tensor_batches, start=1):
        container.add(tensor)
        if accumulation_steps is not None and step % accumulation_steps == 0:
            container.to_cpu_and_numpy()
            observed.append(
                actual_retained_bytes(container.tensors) + actual_retained_bytes(container.arrays)
            )
    if container.tensors is not None:
        container.get_arrays()
        observed.append(
            actual_retained_bytes(container.tensors) + actual_retained_bytes(container.arrays)
        )
    else:
        container.get_arrays()
    return observed
