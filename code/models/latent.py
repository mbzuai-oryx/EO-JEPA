"""Per-step latents shared by training (train_stage2_ac.py) and inference (models/world_model.py).

Each 10-day step holds 2 frames. DOFA encodes every frame on its own; the step token is the mean of its two frames
("mean"), or their average weighted per token by each frame's cloud-free pixel fraction ("cloud"; a step whose two
frames are both fully cloudy at a token falls back to the plain mean). Encoders without per-frame encoding (V-JEPA)
encode the 2-frame tubelet jointly. Tokens are layer-normed over the (possibly multi-layer) feature dimension.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .masking import token_valid

N_STEPS = 15


def encode_latent(enc, batch, token_valid_frac: float, frame_agg: str = "mean"):
    """batch video (B, 30, C, H, W), valid (B, 30, H, W) -> z (B, 15, 256, D) float, token validity (B, 15, 256)."""
    v = batch["video"]
    B, T = v.shape[:2]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if hasattr(enc, "encode_frames"):
            tok = enc.encode_frames(v.flatten(0, 1)).float().view(B, N_STEPS, T // N_STEPS, -1, enc.dim)
            if frame_agg == "cloud":
                w = F.avg_pool2d(batch["valid"].float().flatten(0, 1)[:, None], 8)
                w = w.view(B, N_STEPS, T // N_STEPS, -1, 1)
                w = torch.where(w.sum(2, keepdim=True) > 0, w, torch.ones_like(w))
                z = (tok * w).sum(2) / w.sum(2)
            else:
                z = tok.mean(2)
        else:
            z = enc(v.reshape(B * N_STEPS, T // N_STEPS, *v.shape[2:])).float().view(B, N_STEPS, -1, enc.dim)
    z = F.layer_norm(z.float(), (enc.dim,))
    tv = token_valid(batch["valid"], min_frac=token_valid_frac).reshape(B, N_STEPS, -1)
    return z, tv
