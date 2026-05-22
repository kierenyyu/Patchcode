"""PATCHCODE: discrete latent predictive learning for EEG."""

from .losses import JEPALossConfig
from .masking import MaskConfig, make_mask
from .data import TensorEEGDataset
from .models.jepa import PatchCodeJEPA, PatchCodeJEPAConfig
from .models.tokenizer import RegionAwareTokenizer, TokenizerConfig
from .models.transformer import TransformerConfig
from .patching import EEGPatchConfig, EEGPatchifier, default_region_ids

__all__ = [
    "EEGPatchConfig",
    "EEGPatchifier",
    "JEPALossConfig",
    "MaskConfig",
    "PatchCodeJEPA",
    "PatchCodeJEPAConfig",
    "RegionAwareTokenizer",
    "TensorEEGDataset",
    "TokenizerConfig",
    "TransformerConfig",
    "default_region_ids",
    "make_mask",
]
