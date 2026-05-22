import torch

from patchcode_oss import EEGPatchConfig, RegionAwareTokenizer, TokenizerConfig, TransformerConfig


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = TokenizerConfig(
        patch=EEGPatchConfig(in_channels=21, patch_size=20, num_regions=5),
        encoder=TransformerConfig(d_model=64, n_layers=2, n_heads=4, dropout=0.1),
        latent_dim=32,
        codebook_size=128,
        spectral_bins=11,
    )
    model = RegionAwareTokenizer(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-4)
    x = torch.randn(2, 21, 400, device=device)

    out = model(x)
    out["loss"].backward()
    opt.step()

    print(
        "stage_a",
        f"loss={out['loss'].item():.4f}",
        f"spectral={out['spectral_loss'].item():.4f}",
        f"usage_entropy={out['usage_entropy'].item():.4f}",
    )


if __name__ == "__main__":
    main()
