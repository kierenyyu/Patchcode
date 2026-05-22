from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


class TensorEEGDataset(Dataset[torch.Tensor]):
    """Dataset wrapper for tensors with shape `[N, C, T]`.

    `torch.load(path)` may return either a tensor directly or a dictionary with
    one of the common keys: `x`, `eeg`, `data`, or `signals`.
    """

    def __init__(self, x: torch.Tensor) -> None:
        if x.dim() != 3:
            raise ValueError("Expected EEG tensor with shape [N, C, T].")
        self.x = x.float()

    @classmethod
    def from_pt(cls, path: str | Path) -> "TensorEEGDataset":
        obj: Any = torch.load(Path(path), map_location="cpu")
        if isinstance(obj, torch.Tensor):
            return cls(obj)
        if isinstance(obj, dict):
            for key in ("x", "eeg", "data", "signals"):
                val = obj.get(key)
                if isinstance(val, torch.Tensor):
                    return cls(val)
        raise ValueError("Unsupported .pt format. Expected tensor or dict containing x/eeg/data/signals.")

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.x[idx]
