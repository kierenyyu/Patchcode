import torch

from patchcode_oss import (
    EEGPatchConfig,
    JEPALossConfig,
    MaskConfig,
    PatchCodeJEPA,
    PatchCodeJEPAConfig,
    TokenizerConfig,
    TransformerConfig,
)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer_cfg = TokenizerConfig(
        patch=EEGPatchConfig(in_channels=21, patch_size=20, num_regions=5),
        encoder=TransformerConfig(d_model=64, n_layers=2, n_heads=4, dropout=0.1),
        latent_dim=32,
        codebook_size=128,
        spectral_bins=11,
    )
    cfg = PatchCodeJEPAConfig(
        tokenizer=tokenizer_cfg,
        encoder=TransformerConfig(d_model=64, n_layers=2, n_heads=4, dropout=0.1),
        mask=MaskConfig(mask_type="region_time_block", mask_ratio=0.4, block_len=3, num_blocks=3),
        p2p_loss=JEPALossConfig(loss_type="cosine", normalize_before_loss=True),
        lambda_p2p=1.0,
        lambda_p2c=1.5,
        lambda_c2p=0.3,
    )

    model = PatchCodeJEPA(cfg).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.0e-4)
    x = torch.randn(2, 21, 400, device=device)

    out = model(x)
    out["loss"].backward()
    opt.step()
    model.update_momentum_encoder()

    print(
        "stage_b",
        f"loss={out['loss'].item():.4f}",
        f"p2p={out['loss_p2p'].item():.4f}",
        f"p2c={out['loss_p2c'].item():.4f}",
        f"c2p={out['loss_c2p'].item():.4f}",
        f"mask_ratio={out['mask_tgt'].float().mean().item():.3f}",
    )


if __name__ == "__main__":
    main()
