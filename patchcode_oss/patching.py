from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


DEFAULT_21CH_REGION_IDS = torch.tensor(
    [0, 0, 0, 0, 0, 3, 3, 3, 3, 1, 1, 1, 2, 2, 2, 4, 4, 0, 0, 0, 0],
    dtype=torch.long,
)


@dataclass(frozen=True)
class EEGPatchConfig:
    in_channels: int = 21
    patch_size: int = 20
    num_regions: int = 5
    max_channels: int = 64
    max_time_id: int = 4096
    normalize_input: bool = True


def default_region_ids(in_channels: int, num_regions: int) -> torch.LongTensor:
    if in_channels <= DEFAULT_21CH_REGION_IDS.numel():
        ids = DEFAULT_21CH_REGION_IDS[:in_channels].clone()
    else:
        pad = torch.zeros(in_channels - DEFAULT_21CH_REGION_IDS.numel(), dtype=torch.long)
        ids = torch.cat([DEFAULT_21CH_REGION_IDS, pad], dim=0)
    return ids.clamp(min=0, max=max(0, int(num_regions) - 1))


class EEGPatchifier(nn.Module):
    """Convert raw EEG `[B, C, T]` into non-overlapping channel-time patches.

    PATCHCODE uses a token grid over channels and time. This utility pads/truncates
    channels to a configured montage size and drops trailing samples that do not
    form a complete temporal patch.
    """

    def __init__(self, cfg: EEGPatchConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.input_norm = nn.InstanceNorm1d(int(cfg.in_channels), affine=True) if cfg.normalize_input else nn.Identity()
        self.register_buffer(
            "region_id_per_channel_default",
            default_region_ids(int(cfg.in_channels), int(cfg.num_regions)),
            persistent=False,
        )

    def forward(
        self,
        x_raw: torch.Tensor,
        *,
        region_id_per_channel: Optional[torch.LongTensor] = None,
    ) -> dict[str, torch.Tensor]:
        if x_raw.dim() != 3:
            raise ValueError("x_raw must have shape [B, C, T].")

        B, C, T = x_raw.shape
        C_need = int(self.cfg.in_channels)
        if C < C_need:
            pad = torch.zeros((B, C_need - C, T), dtype=x_raw.dtype, device=x_raw.device)
            x_raw = torch.cat([x_raw, pad], dim=1)
            C = C_need
        elif C > C_need:
            x_raw = x_raw[:, :C_need, :]
            C = C_need

        x_raw = self.input_norm(x_raw)
        P = int(self.cfg.patch_size)
        T_eff = (T // P) * P
        if T_eff < P:
            raise ValueError(f"Input length T={T} is shorter than patch_size={P}.")

        num_time_steps = T_eff // P
        x = x_raw[..., :T_eff]
        patches = x.reshape(B, C, num_time_steps, P).reshape(B, C * num_time_steps, P)

        if region_id_per_channel is None:
            region_id_per_channel = self.region_id_per_channel_default[:C].to(x_raw.device)
        region_ids = region_id_per_channel.view(1, C, 1).expand(B, C, num_time_steps).reshape(B, -1)
        time_ids = torch.arange(num_time_steps, device=x_raw.device).view(1, 1, num_time_steps).expand(B, C, num_time_steps)
        time_ids = time_ids.reshape(B, -1)
        channel_ids = torch.arange(C, device=x_raw.device).view(1, C, 1).expand(B, C, num_time_steps).reshape(B, -1)

        return {
            "patches": patches,
            "region_ids": region_ids,
            "time_ids": time_ids,
            "channel_ids": channel_ids,
            "num_time_steps": torch.tensor(num_time_steps, device=x_raw.device),
        }
