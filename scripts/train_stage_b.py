from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from patchcode_oss import EEGPatchConfig, MaskConfig, PatchCodeJEPA, PatchCodeJEPAConfig, TokenizerConfig, TransformerConfig
from patchcode_oss.data import TensorEEGDataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train PATCHCODE Stage-B pretrainer on a .pt EEG tensor dataset.")
    p.add_argument("--data", required=True, help="Path to .pt tensor [N,C,T] or dict with x/eeg/data/signals.")
    p.add_argument("--tokenizer", default=None, help="Optional Stage-A checkpoint from train_stage_a.py.")
    p.add_argument("--output", default="checkpoints/stage_b_patchcode.pt")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--channels", type=int, default=21)
    p.add_argument("--patch-size", type=int, default=20)
    p.add_argument("--codebook-size", type=int, default=8192)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ds = TensorEEGDataset.from_pt(args.data)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

    tokenizer_cfg = TokenizerConfig(
        patch=EEGPatchConfig(in_channels=args.channels, patch_size=args.patch_size),
        encoder=TransformerConfig(d_model=128, n_layers=4, n_heads=4),
        latent_dim=128,
        codebook_size=args.codebook_size,
        spectral_bins=args.patch_size // 2 + 1,
    )
    cfg = PatchCodeJEPAConfig(
        tokenizer=tokenizer_cfg,
        encoder=TransformerConfig(d_model=256, n_layers=8, n_heads=8),
        mask=MaskConfig(mask_type="region_time_block", mask_ratio=0.4),
        lambda_p2p=1.0,
        lambda_p2c=1.5,
        lambda_c2p=0.3,
    )
    model = PatchCodeJEPA(cfg).to(args.device)
    if args.tokenizer is not None:
        ckpt = torch.load(args.tokenizer, map_location="cpu")
        model.load_tokenizer_state_dict(ckpt["model"])

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    model.train()
    for epoch in range(args.epochs):
        for step, x in enumerate(loader):
            x = x.to(args.device)
            out = model(x)
            out["loss"].backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            model.update_momentum_encoder()
            if step % 20 == 0:
                print(
                    f"epoch={epoch} step={step} loss={out['loss'].item():.4f} "
                    f"p2p={out['loss_p2p'].item():.4f} p2c={out['loss_p2c'].item():.4f} c2p={out['loss_c2p'].item():.4f}"
                )

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": cfg}, args.output)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
