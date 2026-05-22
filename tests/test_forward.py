import torch

from patchcode_oss import EEGPatchConfig, MaskConfig, PatchCodeJEPA, PatchCodeJEPAConfig
from patchcode_oss import RegionAwareTokenizer, TokenizerConfig, TransformerConfig


def tiny_tokenizer_config() -> TokenizerConfig:
    return TokenizerConfig(
        patch=EEGPatchConfig(in_channels=8, patch_size=10, num_regions=5),
        encoder=TransformerConfig(d_model=32, n_layers=1, n_heads=4, dropout=0.0),
        latent_dim=16,
        codebook_size=32,
        spectral_bins=6,
    )


def test_stage_a_tokenizer_forward_backward() -> None:
    model = RegionAwareTokenizer(tiny_tokenizer_config())
    x = torch.randn(2, 8, 100)
    out = model(x)
    assert out["code_ids"].shape == (2, 80)
    assert out["loss"].ndim == 0
    out["loss"].backward()


def test_stage_b_patchcode_forward_backward() -> None:
    cfg = PatchCodeJEPAConfig(
        tokenizer=tiny_tokenizer_config(),
        encoder=TransformerConfig(d_model=32, n_layers=1, n_heads=4, dropout=0.0),
        mask=MaskConfig(mask_type="region_time_block", mask_ratio=0.4, block_len=2, num_blocks=2),
    )
    model = PatchCodeJEPA(cfg)
    x = torch.randn(2, 8, 100)
    out = model(x)
    assert out["mask_tgt"].shape == (2, 80)
    assert out["code_ids"].shape == (2, 80)
    assert out["loss"].ndim == 0
    out["loss"].backward()
