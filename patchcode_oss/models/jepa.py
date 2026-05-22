from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..losses import JEPALossConfig, compute_jepa_total_loss
from ..masking import MaskConfig, make_mask
from ..patching import EEGPatchifier
from ..utils.ema import update_ema_params
from .tokenizer import TokenizerConfig, RegionAwareTokenizer
from .transformer import TransformerConfig, TransformerEncoder


@dataclass(frozen=True)
class PatchCodeJEPAConfig:
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    encoder: TransformerConfig = field(default_factory=lambda: TransformerConfig(d_model=256, n_layers=8, n_heads=8))
    mask: MaskConfig = field(default_factory=lambda: MaskConfig(mask_type="region_time_block", mask_ratio=0.4))
    p2p_loss: JEPALossConfig = field(default_factory=JEPALossConfig)
    momentum: float = 0.996
    lambda_p2p: float = 1.0
    lambda_p2c: float = 1.5
    lambda_c2p: float = 0.3
    freeze_tokenizer: bool = True
    use_region_attention_bias: bool = True


class ContinuousPatchEmbed(nn.Module):
    """Stage-B continuous patch embedding.

    The encoder receives continuous EEG patches. Discrete codes from Stage A are
    used only as supervision targets, never as encoder input.
    """

    def __init__(self, tokenizer_cfg: TokenizerConfig, d_model: int) -> None:
        super().__init__()
        self.patchifier = EEGPatchifier(tokenizer_cfg.patch)
        P = int(tokenizer_cfg.patch.patch_size)
        self.patch_proj = nn.Sequential(nn.Linear(P, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.time_embed = nn.Embedding(int(tokenizer_cfg.patch.max_time_id), d_model)
        self.region_embed = nn.Embedding(int(tokenizer_cfg.patch.num_regions), d_model)
        self.channel_embed = nn.Embedding(int(tokenizer_cfg.patch.max_channels), d_model)
        self.num_regions = int(tokenizer_cfg.patch.num_regions)
        self.max_time_id = int(tokenizer_cfg.patch.max_time_id)
        self.max_channels = int(tokenizer_cfg.patch.max_channels)

    def forward(
        self,
        x_raw: torch.Tensor,
        *,
        region_id_per_channel: Optional[torch.LongTensor] = None,
    ) -> dict[str, torch.Tensor]:
        out = self.patchifier(x_raw, region_id_per_channel=region_id_per_channel)
        h = self.patch_proj(out["patches"])
        h = (
            h
            + self.time_embed(out["time_ids"].clamp(min=0, max=self.max_time_id - 1))
            + self.region_embed(out["region_ids"].clamp(min=0, max=self.num_regions - 1))
            + self.channel_embed(out["channel_ids"].clamp(min=0, max=self.max_channels - 1))
        )
        out["tokens"] = h
        return out


class PatchCodeJEPA(nn.Module):
    """Stage-B PATCHCODE pretrainer with P2P, P2C, and C2P objectives."""

    def __init__(self, cfg: PatchCodeJEPAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tokenizer = RegionAwareTokenizer(cfg.tokenizer)
        if cfg.freeze_tokenizer:
            self.tokenizer.eval()
            for p in self.tokenizer.parameters():
                p.requires_grad = False

        d_model = int(cfg.encoder.d_model)
        self.patch_embed = ContinuousPatchEmbed(cfg.tokenizer, d_model=d_model)
        self.encoder = TransformerEncoder(cfg.encoder)
        self.momentum_encoder = TransformerEncoder(cfg.encoder)
        self.momentum_encoder.load_state_dict(self.encoder.state_dict())
        for p in self.momentum_encoder.parameters():
            p.requires_grad = False

        self.p2p_predictor = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.p2c_head = nn.Linear(d_model, int(cfg.tokenizer.codebook_size))
        self.c2p_predictor = nn.Sequential(
            nn.Linear(int(cfg.tokenizer.latent_dim), d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.compare_ln = nn.LayerNorm(d_model, elementwise_affine=False)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.mask_token, std=0.02)
        self.region_bias_table = nn.Parameter(torch.zeros(int(cfg.tokenizer.patch.num_regions), int(cfg.tokenizer.patch.num_regions)))

    def build_region_attn_bias(self, region_ids: torch.LongTensor) -> torch.Tensor:
        r_i = region_ids.unsqueeze(-1)
        r_j = region_ids.unsqueeze(-2)
        bias = self.region_bias_table[r_i, r_j]
        return bias.unsqueeze(1)

    def train(self, mode: bool = True) -> "PatchCodeJEPA":
        super().train(mode)
        if self.cfg.freeze_tokenizer:
            self.tokenizer.eval()
        self.momentum_encoder.eval()
        return self

    @torch.no_grad()
    def update_momentum_encoder(self) -> None:
        update_ema_params(online=self.encoder, target=self.momentum_encoder, momentum=float(self.cfg.momentum))

    @torch.no_grad()
    def load_tokenizer_state_dict(self, state_dict: dict[str, torch.Tensor], strict: bool = True) -> None:
        self.tokenizer.load_state_dict(state_dict, strict=strict)
        if self.cfg.freeze_tokenizer:
            self.tokenizer.eval()

    def encode(
        self,
        x_raw: torch.Tensor,
        *,
        region_id_per_channel: Optional[torch.LongTensor] = None,
    ) -> torch.Tensor:
        emb = self.patch_embed(x_raw, region_id_per_channel=region_id_per_channel)
        attn_bias = self.build_region_attn_bias(emb["region_ids"]) if self.cfg.use_region_attention_bias else None
        return self.encoder(emb["tokens"], attn_bias=attn_bias)

    def forward(
        self,
        x_raw: torch.Tensor,
        *,
        region_id_per_channel: Optional[torch.LongTensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> dict[str, torch.Tensor]:
        emb = self.patch_embed(x_raw, region_id_per_channel=region_id_per_channel)
        x_tokens = emb["tokens"]
        region_ids = emb["region_ids"]
        time_ids = emb["time_ids"]

        with torch.no_grad() if self.cfg.freeze_tokenizer else torch.enable_grad():
            tok_out = self.tokenizer.encode(x_raw, region_id_per_channel=region_id_per_channel)
            code_ids = tok_out["code_ids"]

        mask_tgt = make_mask(time_ids=time_ids, region_ids=region_ids, cfg=self.cfg.mask, generator=generator)
        x_masked = x_tokens.clone()
        x_masked[mask_tgt] = self.mask_token

        attn_bias = self.build_region_attn_bias(region_ids) if self.cfg.use_region_attention_bias else None
        h_ctx = self.encoder(x_masked, attn_bias=attn_bias)
        with torch.no_grad():
            h_tgt = self.momentum_encoder(x_tokens, attn_bias=attn_bias)

        mask_flat = mask_tgt.reshape(-1)
        h_ctx_m = h_ctx.reshape(-1, h_ctx.shape[-1])[mask_flat]
        h_tgt_m = h_tgt.reshape(-1, h_tgt.shape[-1])[mask_flat]
        code_m = code_ids.reshape(-1)[mask_flat]

        p2p_pred = self.p2p_predictor(h_ctx_m)
        p2p_loss = compute_jepa_total_loss(self.compare_ln(p2p_pred), self.compare_ln(h_tgt_m.detach()), self.cfg.p2p_loss)

        p2c_logits = self.p2c_head(h_ctx_m)
        p2c_loss = F.cross_entropy(p2c_logits, code_m)

        code_emb = F.embedding(code_m, self.tokenizer.codebook.detach())
        c2p_pred = self.c2p_predictor(code_emb)
        c2p_loss = F.mse_loss(self.compare_ln(c2p_pred), self.compare_ln(h_ctx_m))

        loss = (
            float(self.cfg.lambda_p2p) * p2p_loss
            + float(self.cfg.lambda_p2c) * p2c_loss
            + float(self.cfg.lambda_c2p) * c2p_loss
        )

        return {
            "loss": loss,
            "loss_p2p": p2p_loss.detach(),
            "loss_p2c": p2c_loss.detach(),
            "loss_c2p": c2p_loss.detach(),
            "mask_tgt": mask_tgt,
            "code_ids": code_ids,
            "tokens": x_tokens,
            "tokens_masked": x_masked,
            "h_ctx": h_ctx,
            "h_tgt": h_tgt,
            "p2p_pred": p2p_pred,
            "p2c_logits": p2c_logits,
            "c2p_pred": c2p_pred,
        }
