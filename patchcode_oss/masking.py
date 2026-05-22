from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass(frozen=True)
class MaskConfig:
    mask_type: str = "region_time_block"
    mask_ratio: float = 0.6
    block_len: int = 4
    num_blocks: int = 4
    min_keep_ratio: float = 0.1


def make_mask(
    *,
    time_ids: torch.LongTensor,
    region_ids: torch.LongTensor,
    cfg: MaskConfig,
    generator: Optional[torch.Generator] = None,
) -> torch.BoolTensor:
    """Return a boolean mask of shape [B, L] where True means 'masked/target'."""
    if time_ids.shape != region_ids.shape:
        raise ValueError("time_ids and region_ids must have the same shape [B, L].")
    if time_ids.dim() != 2:
        raise ValueError("time_ids and region_ids must be rank-2 tensors [B, L].")

    B, L = time_ids.shape
    device = time_ids.device

    mask = torch.zeros((B, L), dtype=torch.bool, device=device)
    min_keep = max(1, int(L * float(cfg.min_keep_ratio)))
    target_num_mask = max(1, int(L * float(cfg.mask_ratio)))
    allowed_mask = max(1, L - min_keep)
    target_num_mask = min(target_num_mask, allowed_mask)

    def _randint(low: int, high: int, size: tuple[int, ...]) -> torch.LongTensor:
        return torch.randint(low, high, size, device=device, generator=generator)

    mtype = str(cfg.mask_type)
    if mtype == "random":
        rand = torch.rand((B, L), device=device, generator=generator)
        mask = rand < float(cfg.mask_ratio)
    elif mtype == "temporal_block":
        for b in range(B):
            uniq_t = time_ids[b].unique(sorted=True)
            Tuniq = int(uniq_t.numel())
            if Tuniq == 0:
                continue
            cur = torch.zeros((L,), dtype=torch.bool, device=device)
            for _ in range(int(cfg.num_blocks)):
                start_idx = int(_randint(0, Tuniq, (1,)).item())
                end_idx = min(Tuniq, start_idx + int(cfg.block_len))
                t_start = uniq_t[start_idx]
                t_end = uniq_t[end_idx - 1]
                cur |= (time_ids[b] >= t_start) & (time_ids[b] <= t_end)
            mask[b] = cur
    elif mtype == "region_block":
        for b in range(B):
            uniq_r = region_ids[b].unique()
            R = int(uniq_r.numel())
            if R == 0:
                continue
            perm = uniq_r[torch.randperm(R, device=device, generator=generator)]
            cur = torch.zeros((L,), dtype=torch.bool, device=device)
            for r in perm:
                in_region = region_ids[b] == r
                if cur.sum() + in_region.sum() > target_num_mask and cur.sum() > 0:
                    break
                cur |= in_region
                if int(cur.sum()) >= target_num_mask:
                    break
            mask[b] = cur
    elif mtype == "jepa_context_block":
        context_ratio = 1.0 - float(cfg.mask_ratio)
        for b in range(B):
            uniq_r = region_ids[b].unique()
            uniq_t = time_ids[b].unique(sorted=True)
            R = int(uniq_r.numel())
            Tuniq = int(uniq_t.numel())
            if R == 0 or Tuniq == 0:
                continue

            target_context = max(1, int(L * context_ratio))
            _ = max(1, target_context // max(1, int(cfg.num_blocks)))

            context_mask = torch.zeros((L,), dtype=torch.bool, device=device)
            for _ in range(int(cfg.num_blocks)):
                num_ctx_regions = min(R, max(1, int(_randint(1, 3, (1,)).item())))
                ctx_region_idx = torch.randperm(R, device=device, generator=generator)[:num_ctx_regions]
                ctx_regions = uniq_r[ctx_region_idx]

                blk = max(1, int(cfg.block_len))
                max_start = max(0, Tuniq - blk)
                start_idx = int(_randint(0, max_start + 1, (1,)).item())
                t_start = uniq_t[start_idx]
                t_end = t_start + (blk - 1)

                for r in ctx_regions:
                    in_region = region_ids[b] == r
                    in_time = (time_ids[b] >= t_start) & (time_ids[b] <= t_end)
                    context_mask |= in_region & in_time

            mask[b] = ~context_mask
    else:
        for b in range(B):
            uniq_r = region_ids[b].unique()
            uniq_t = time_ids[b].unique(sorted=True)
            if uniq_r.numel() == 0 or uniq_t.numel() == 0:
                continue
            cur = torch.zeros((L,), dtype=torch.bool, device=device)
            Tuniq = int(uniq_t.numel())
            blk = max(1, int(cfg.block_len))
            for _ in range(int(cfg.num_blocks)):
                r = uniq_r[int(_randint(0, int(uniq_r.numel()), (1,)).item())]
                max_start = max(0, Tuniq - blk)
                start_idx = int(_randint(0, max_start + 1, (1,)).item())
                t_start = uniq_t[start_idx]
                t_end = t_start + (blk - 1)
                in_region = region_ids[b] == r
                in_time = (time_ids[b] >= t_start) & (time_ids[b] <= t_end)
                cur |= in_region & in_time

            if int(cur.sum()) < target_num_mask:
                remaining = min(target_num_mask - int(cur.sum()), allowed_mask - int(cur.sum()))
                if remaining > 0:
                    cand = torch.arange(L, device=device)[~cur]
                    if cand.numel() > 0:
                        choice = cand[torch.randperm(cand.numel(), device=device, generator=generator)[:remaining]]
                        cur[choice] = True
            mask[b] = cur

    if mtype != "jepa_context_block":
        for b in range(B):
            num_mask = int(mask[b].sum().item())
            num_keep = L - num_mask

            if num_keep < min_keep:
                masked_idx = torch.nonzero(mask[b], as_tuple=False).view(-1)
                num_to_unmask = min_keep - num_keep
                if masked_idx.numel() > 0 and num_to_unmask > 0:
                    choice = masked_idx[
                        torch.randperm(masked_idx.numel(), device=device, generator=generator)[:num_to_unmask]
                    ]
                    mask[b, choice] = False

            num_mask = int(mask[b].sum().item())
            if num_mask < target_num_mask:
                remaining_allowed = (L - min_keep) - num_mask
                need = min(target_num_mask - num_mask, remaining_allowed)
                if need > 0:
                    unmasked_idx = torch.nonzero(~mask[b], as_tuple=False).view(-1)
                    if unmasked_idx.numel() > 0:
                        choice = unmasked_idx[
                            torch.randperm(unmasked_idx.numel(), device=device, generator=generator)[:need]
                        ]
                        mask[b, choice] = True

            num_mask = int(mask[b].sum().item())
            if num_mask > target_num_mask:
                masked_idx = torch.nonzero(mask[b], as_tuple=False).view(-1)
                drop = num_mask - target_num_mask
                if masked_idx.numel() > 0 and drop > 0:
                    choice = masked_idx[
                        torch.randperm(masked_idx.numel(), device=device, generator=generator)[:drop]
                    ]
                    mask[b, choice] = False

    return mask

