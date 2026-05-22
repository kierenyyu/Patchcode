from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..patching import EEGPatchConfig, EEGPatchifier
from .transformer import TransformerConfig, TransformerEncoder


@dataclass(frozen=True)
class TokenizerConfig:
    patch: EEGPatchConfig = field(default_factory=EEGPatchConfig)
    encoder: TransformerConfig = field(default_factory=lambda: TransformerConfig(d_model=128, n_layers=4, n_heads=4))
    latent_dim: int = 128
    codebook_size: int = 8192
    spectral_bins: int = 50
    commitment_weight: float = 0.25
    region_contrastive_weight: float = 0.1
    usage_weight: float = 1.0e-3
    ema_decay: float = 0.99
    ema_eps: float = 1.0e-5


class EMAVectorQuantizer(nn.Module):
    """EMA vector quantizer used by the Stage-A tokenizer."""

    def __init__(self, codebook_size: int, dim: int, decay: float = 0.99, eps: float = 1.0e-5) -> None:
        super().__init__()
        self.codebook_size = int(codebook_size)
        self.dim = int(dim)
        self.decay = float(decay)
        self.eps = float(eps)

        embed = torch.randn(self.codebook_size, self.dim) / (self.dim**0.5)
        self.register_buffer("embedding", embed)
        self.register_buffer("ema_cluster_size", torch.zeros(self.codebook_size))
        self.register_buffer("ema_embedding", embed.clone())

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.LongTensor, torch.Tensor]:
        if z.shape[-1] != self.dim:
            raise ValueError(f"Expected latent dim {self.dim}, got {z.shape[-1]}.")

        flat = z.reshape(-1, self.dim)
        dist = (
            flat.pow(2).sum(dim=1, keepdim=True)
            - 2 * flat @ self.embedding.t()
            + self.embedding.pow(2).sum(dim=1).unsqueeze(0)
        )
        indices = dist.argmin(dim=1)
        quantized = F.embedding(indices, self.embedding).view_as(z)

        if self.training:
            one_hot = F.one_hot(indices, self.codebook_size).type_as(flat)
            cluster_size = one_hot.sum(dim=0)
            embed_sum = one_hot.t() @ flat.detach()

            self.ema_cluster_size.mul_(self.decay).add_(cluster_size, alpha=1.0 - self.decay)
            self.ema_embedding.mul_(self.decay).add_(embed_sum, alpha=1.0 - self.decay)

            n = self.ema_cluster_size.sum()
            smoothed = (self.ema_cluster_size + self.eps) / (n + self.codebook_size * self.eps) * n
            self.embedding.copy_(self.ema_embedding / smoothed.unsqueeze(1).clamp_min(self.eps))

        commitment = F.mse_loss(z, quantized.detach())
        quantized_st = z + (quantized - z).detach()
        return quantized_st, indices.view(z.shape[:-1]), commitment


class RegionAwareTokenizer(nn.Module):
    """Stage-A PATCHCODE tokenizer.

    It maps continuous EEG patches to discrete codes. Training uses spectral
    reconstruction plus a mild region-contrastive regularizer and a code-usage
    entropy term, matching the paper's Stage-A role.
    """

    def __init__(self, cfg: TokenizerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.patchifier = EEGPatchifier(cfg.patch)
        P = int(cfg.patch.patch_size)
        self.patch_proj = nn.Sequential(
            nn.Linear(P, int(cfg.encoder.d_model)),
            nn.GELU(),
            nn.Linear(int(cfg.encoder.d_model), int(cfg.encoder.d_model)),
        )
        self.time_embed = nn.Embedding(int(cfg.patch.max_time_id), int(cfg.encoder.d_model))
        self.region_embed = nn.Embedding(int(cfg.patch.num_regions), int(cfg.encoder.d_model))
        self.channel_embed = nn.Embedding(int(cfg.patch.max_channels), int(cfg.encoder.d_model))
        self.encoder = TransformerEncoder(cfg.encoder)
        self.to_latent = nn.Linear(int(cfg.encoder.d_model), int(cfg.latent_dim))
        self.quantizer = EMAVectorQuantizer(
            codebook_size=int(cfg.codebook_size),
            dim=int(cfg.latent_dim),
            decay=float(cfg.ema_decay),
            eps=float(cfg.ema_eps),
        )
        self.decoder = nn.Sequential(
            nn.Linear(int(cfg.latent_dim), int(cfg.encoder.d_model)),
            nn.GELU(),
            nn.Linear(int(cfg.encoder.d_model), 2 * int(cfg.spectral_bins)),
        )

    @property
    def codebook(self) -> torch.Tensor:
        return self.quantizer.embedding

    def encode(
        self,
        x_raw: torch.Tensor,
        *,
        region_id_per_channel: Optional[torch.LongTensor] = None,
    ) -> dict[str, torch.Tensor]:
        batch = self.patchifier(x_raw, region_id_per_channel=region_id_per_channel)
        patches = batch["patches"]
        region_ids = batch["region_ids"]
        time_ids = batch["time_ids"]
        channel_ids = batch["channel_ids"]

        h = self.patch_proj(patches)
        h = (
            h
            + self.time_embed(time_ids.clamp(min=0, max=int(self.cfg.patch.max_time_id) - 1))
            + self.region_embed(region_ids.clamp(min=0, max=int(self.cfg.patch.num_regions) - 1))
            + self.channel_embed(channel_ids.clamp(min=0, max=int(self.cfg.patch.max_channels) - 1))
        )
        h = self.encoder(h)
        z = self.to_latent(h)
        z_q, code_ids, commitment_loss = self.quantizer(z)
        batch.update({"latent": z, "quantized": z_q, "code_ids": code_ids, "commitment_loss": commitment_loss})
        return batch

    def forward(
        self,
        x_raw: torch.Tensor,
        *,
        region_id_per_channel: Optional[torch.LongTensor] = None,
    ) -> dict[str, torch.Tensor]:
        out = self.encode(x_raw, region_id_per_channel=region_id_per_channel)
        patches = out["patches"]
        pred = self.decoder(out["quantized"])
        bins = min(int(self.cfg.spectral_bins), patches.shape[-1] // 2 + 1)
        pred_amp = pred[..., : int(self.cfg.spectral_bins)][..., :bins]
        pred_phase = pred[..., int(self.cfg.spectral_bins) :][..., :bins]

        fft = torch.fft.rfft(patches, dim=-1)[..., :bins]
        target_amp = torch.log1p(torch.abs(fft))
        target_phase = torch.atan2(fft.imag, fft.real)
        spectral_loss = F.mse_loss(pred_amp, target_amp) + F.mse_loss(pred_phase, target_phase)

        region_loss = region_contrastive_loss(out["latent"], out["region_ids"], int(self.cfg.patch.num_regions))
        usage_loss = -code_usage_entropy(out["code_ids"], int(self.cfg.codebook_size))
        total = (
            spectral_loss
            + float(self.cfg.commitment_weight) * out["commitment_loss"]
            + float(self.cfg.region_contrastive_weight) * region_loss
            + float(self.cfg.usage_weight) * usage_loss
        )
        out.update(
            {
                "loss": total,
                "spectral_loss": spectral_loss.detach(),
                "commitment_loss": out["commitment_loss"].detach(),
                "region_loss": region_loss.detach(),
                "usage_entropy": (-usage_loss).detach(),
                "pred_spectrum": pred,
            }
        )
        return out


def region_contrastive_loss(z: torch.Tensor, region_ids: torch.LongTensor, num_regions: int) -> torch.Tensor:
    """Pull token embeddings toward their batch-level region prototypes."""
    if z.numel() == 0:
        return z.new_tensor(0.0)
    z_norm = F.normalize(z, dim=-1)
    loss = z.new_tensor(0.0)
    count = 0
    for r in range(int(num_regions)):
        mask = region_ids == r
        if not bool(mask.any()):
            continue
        vals = z_norm[mask]
        proto = F.normalize(vals.mean(dim=0, keepdim=True), dim=-1)
        loss = loss + (1.0 - (vals * proto).sum(dim=-1)).mean()
        count += 1
    if count == 0:
        return z.new_tensor(0.0)
    return loss / count


def code_usage_entropy(code_ids: torch.LongTensor, codebook_size: int) -> torch.Tensor:
    counts = torch.bincount(code_ids.reshape(-1), minlength=int(codebook_size)).float()
    probs = counts / counts.sum().clamp_min(1.0)
    nonzero = probs > 0
    return -(probs[nonzero] * probs[nonzero].log()).sum()
