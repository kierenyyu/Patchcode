# PATCHCODE

Official implementation for ICML 2026 Paper **PATCHCODE: Discrete Latent Predictive Learning for EEG Foundation Model**.

This repository contains implementation of the core method described in the paper:

- **Stage A: Region-aware tokenizer**
  - Converts continuous EEG patches into discrete code indices.
  - Trains with frequency-domain reconstruction targets.
  - Includes vector quantization, code-usage entropy, and region-aware regularization.
- **Stage B: PATCHCODE predictive pretraining**
  - Encodes continuous masked EEG patches.
  - Uses a momentum teacher for patch-to-patch prediction.
  - Uses frozen tokenizer codes for patch-to-code and code-to-patch supervision.
  - Supports learnable region-region attention bias and region-guided block masking.

## Repository Layout

```text
patchcode_oss/
  models/
    tokenizer.py      # Stage-A region-aware discrete tokenizer
    jepa.py           # Stage-B PATCHCODE pretraining model
    transformer.py    # Lightweight Transformer encoder
  masking.py          # random, temporal, region, region-time masking
  patching.py         # EEG patchification and default region IDs
  losses.py           # JEPA-style representation losses
examples/
  stage_a_tokenizer_step.py
  stage_b_pretrain_step.py
scripts/
  train_stage_a.py      # train tokenizer from a .pt tensor dataset
  train_stage_b.py      # train PATCHCODE encoder from a .pt tensor dataset
configs/
  patchcode_tiny.json
tests/
  test_forward.py
```

## Installation

```bash
pip install -e ".[dev]"
```

For a minimal install without test dependencies:

```bash
pip install -r requirements.txt
```

To install as a local command-line tool:

```bash
pip install -e .
patchcode --help
```

## Quick Start

Run one Stage-A tokenizer optimization step on random EEG:

```bash
python -m examples.stage_a_tokenizer_step
```

Run one Stage-B PATCHCODE pretraining step on random EEG:

```bash
python -m examples.stage_b_pretrain_step
```

Run tests:

```bash
pytest
```

## Training on Your Data

The lightweight training scripts accept a PyTorch `.pt` file containing either:

- a tensor with shape `[N, C, T]`, or
- a dictionary with one of `x`, `eeg`, `data`, or `signals` mapped to a `[N, C, T]` tensor.

Train Stage A:

```bash
python scripts/train_stage_a.py --data path/to/eeg_tensor.pt --output checkpoints/stage_a_tokenizer.pt
```

Train Stage B:

```bash
python scripts/train_stage_b.py \
  --data path/to/eeg_tensor.pt \
  --tokenizer checkpoints/stage_a_tokenizer.pt \
  --output checkpoints/stage_b_patchcode.pt
```

## Basic API

```python
import torch
from patchcode_oss import (
    EEGPatchConfig,
    MaskConfig,
    PatchCodeJEPA,
    PatchCodeJEPAConfig,
    TokenizerConfig,
    TransformerConfig,
)

tokenizer_cfg = TokenizerConfig(
    patch=EEGPatchConfig(in_channels=21, patch_size=20, num_regions=5),
    encoder=TransformerConfig(d_model=64, n_layers=2, n_heads=4),
    latent_dim=32,
    codebook_size=128,
    spectral_bins=11,
)

cfg = PatchCodeJEPAConfig(
    tokenizer=tokenizer_cfg,
    encoder=TransformerConfig(d_model=64, n_layers=2, n_heads=4),
    mask=MaskConfig(mask_type="region_time_block", mask_ratio=0.4),
    lambda_p2p=1.0,
    lambda_p2c=1.5,
    lambda_c2p=0.3,
)

model = PatchCodeJEPA(cfg)
x = torch.randn(2, 21, 400)  # [batch, channels, time]
out = model(x)
out["loss"].backward()
```

## Notes

- Input tensors use shape `[B, C, T]`.
- Default region IDs follow a compact 21-channel 10-20 style montage. Pass `region_id_per_channel` to override them for other montages.
- Stage B freezes the tokenizer by default. For paper-scale experiments, train Stage A first, load the tokenizer weights into Stage B, then pretrain the encoder.
- The included examples use tiny CPU-friendly settings. They are not the paper-scale configuration.

## Citation

If you use this code, please cite the PATCHCODE paper. 
