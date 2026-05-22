from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from patchcode_oss import EEGPatchConfig, RegionAwareTokenizer, TokenizerConfig, TransformerConfig
from patchcode_oss.data import TensorEEGDataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train PATCHCODE Stage-A tokenizer on a .pt EEG tensor dataset.")
    p.add_argument("--data", required=True, help="Path to .pt tensor [N,C,T] or dict with x/eeg/data/signals.")
    p.add_argument("--output", default="checkpoints/stage_a_tokenizer.pt")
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

    cfg = TokenizerConfig(
        patch=EEGPatchConfig(in_channels=args.channels, patch_size=args.patch_size),
        encoder=TransformerConfig(d_model=128, n_layers=4, n_heads=4),
        latent_dim=128,
        codebook_size=args.codebook_size,
        spectral_bins=args.patch_size // 2 + 1,
    )
    model = RegionAwareTokenizer(cfg).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    model.train()
    for epoch in range(args.epochs):
        for step, x in enumerate(loader):
            x = x.to(args.device)
            out = model(x)
            out["loss"].backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            if step % 20 == 0:
                print(f"epoch={epoch} step={step} loss={out['loss'].item():.4f}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": cfg}, args.output)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
