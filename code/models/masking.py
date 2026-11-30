"""Token validity and V-JEPA 2 multi-block masking on the (15, 16, 16) token grid."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def token_valid(valid: torch.Tensor, tubelet: int = 2, patch: int = 8, min_frac: float = 0.5) -> torch.Tensor:
    """Pixel validity (B, T, H, W) -> token validity (B, T/tubelet * H/p * W/p): >= min_frac pixels valid."""
    B, T, H, W = valid.shape
    frac = F.avg_pool3d(valid.float().unsqueeze(1), (tubelet, patch, patch)).flatten(1)
    return frac >= min_frac


# V-JEPA 2 defaults: 8 short-range blocks at 15% area + 2 long-range blocks at 70% area, full temporal extent.
GENERATORS = ({"spatial_scale": 0.15, "num_blocks": 8}, {"spatial_scale": 0.70, "num_blocks": 2})


def _block_mask(g: int, t: int, h: int, w: int, n: int, gen: torch.Generator) -> torch.Tensor:
    m = torch.zeros(t, g, g, dtype=torch.bool)
    for _ in range(n):
        top = int(torch.randint(0, g - h + 1, (1,), generator=gen))
        left = int(torch.randint(0, g - w + 1, (1,), generator=gen))
        m[:, top:top + h, left:left + w] = True
    return m.flatten()


def multiblock_masks(B: int, t: int = 15, g: int = 16, spatial_scale: float = 0.15, num_blocks: int = 8,
                     aspect=(0.75, 1.5), gen: torch.Generator | None = None, min_keep_frac: float = 0.1,
                     max_tries: int = 50):
    """One V-JEPA mask generator. Block size is sampled once per batch, positions per sample.
    Positions are resampled until >= min_keep_frac of tokens stay as context (V-JEPA's min_keep; without it
    two 70% blocks can cover everything and the batch-min truncation leaves a single context token).
    Returns (ctx_idx, tgt_idx), each (B, N) long, truncated to the batch minimum by random subsampling."""
    gen = gen or torch.Generator().manual_seed(int(torch.randint(0, 2**31, (1,))))
    area = spatial_scale * g * g
    ar = math.exp(float(torch.empty(1).uniform_(math.log(aspect[0]), math.log(aspect[1]), generator=gen)))
    h = max(1, min(g, round(math.sqrt(area * ar))))
    w = max(1, min(g, round(math.sqrt(area / ar))))
    ctx, tgt = [], []
    min_keep = int(min_keep_frac * t * g * g)
    for _ in range(B):
        for _ in range(max_tries):
            m = _block_mask(g, t, h, w, num_blocks, gen)
            if (~m).sum() >= min_keep:
                break
        if m.all():  # never leave an empty context
            m[torch.randint(0, m.numel(), (1,), generator=gen)] = False
        ctx.append(torch.nonzero(~m).squeeze(1))
        tgt.append(torch.nonzero(m).squeeze(1))

    def trunc(xs):
        n = min(len(x) for x in xs)
        return torch.stack([x[torch.randperm(len(x), generator=gen)[:n]].sort().values for x in xs])

    return trunc(ctx), trunc(tgt)
