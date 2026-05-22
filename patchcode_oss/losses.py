from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F


LossType = Literal["cosine", "mse", "l2"]


@dataclass(frozen=True)
class JEPALossConfig:
    loss_type: LossType = "cosine"
    normalize_before_loss: bool = True
    lambda_std_match: float = 1.0e-3


def _maybe_normalize(x: torch.Tensor, normalize: bool) -> torch.Tensor:
    if not normalize:
        return x
    return F.normalize(x, dim=-1)


def jepa_loss(
    y_hat: torch.Tensor,
    y_target: torch.Tensor,
    *,
    loss_type: LossType = "cosine",
    normalize_before_loss: bool = True,
) -> torch.Tensor:
    if y_hat.shape != y_target.shape:
        raise ValueError("y_hat and y_target must have the same shape.")
    if y_hat.numel() == 0:
        return y_hat.new_tensor(0.0)

    yh = _maybe_normalize(y_hat, normalize_before_loss)
    yt = _maybe_normalize(y_target, normalize_before_loss)

    if loss_type == "cosine":
        return (1.0 - (yh * yt).sum(dim=-1)).mean()
    if loss_type == "mse":
        return F.mse_loss(yh, yt)
    if loss_type == "l2":
        return torch.sqrt(((yh - yt) ** 2).sum(dim=-1) + 1e-12).mean()
    raise ValueError(f"Unsupported loss_type: {loss_type}")


def std_match_loss(y_hat: torch.Tensor, y_target: torch.Tensor) -> torch.Tensor:
    if y_hat.numel() == 0:
        return y_hat.new_tensor(0.0)
    pred_std = y_hat.float().std(dim=0, unbiased=False)
    tgt_std = y_target.float().std(dim=0, unbiased=False)
    return F.mse_loss(pred_std, tgt_std)


def compute_jepa_total_loss(
    y_hat: torch.Tensor,
    y_target: torch.Tensor,
    cfg: JEPALossConfig,
) -> torch.Tensor:
    core = jepa_loss(
        y_hat,
        y_target,
        loss_type=cfg.loss_type,
        normalize_before_loss=cfg.normalize_before_loss,
    )
    if cfg.lambda_std_match <= 0:
        return core
    return core + float(cfg.lambda_std_match) * std_match_loss(y_hat, y_target)

