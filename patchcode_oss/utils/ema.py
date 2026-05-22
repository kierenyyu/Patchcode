from __future__ import annotations

import torch


@torch.no_grad()
def update_ema_params(
    *,
    online: torch.nn.Module,
    target: torch.nn.Module,
    momentum: float,
) -> None:
    m = float(momentum)
    online_params = list(online.parameters())
    target_params = list(target.parameters())
    if len(online_params) != len(target_params):
        raise ValueError("online and target modules must have the same number of parameters.")
    for p_online, p_target in zip(online_params, target_params):
        p_target.data.mul_(m).add_(p_online.data, alpha=1.0 - m)
