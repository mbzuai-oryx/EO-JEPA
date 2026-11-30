"""V-JEPA 2 ViT-L encoder adapted to EarthNet2021.

Surgery on the pretrained checkpoint (patch 16, RGB, 256 px):
  * patch 16 -> 8 by pseudo-inverse resize of the Conv3d kernel (w8 = R^T w16, R = bilinear 8->16
    upsampling), so an 8x8 patch responds like its 2x-upsampled 16x16 version. 128 px -> 16x16 grid,
    which is the grid the 3D-RoPE was pretrained on.
  * channels RGB -> R,G,B,NIR with NIR filter = mean(R, G) filters.
  * tubelet 2 unchanged: 30 frames -> 15 temporal slots, 3840 tokens.
forward(video, keep_idx) runs only the kept tokens (JEPA context) with RoPE positions of those tokens.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import VJEPA2Config, VJEPA2Model
from transformers.models.vjepa2.modeling_vjepa2 import VJEPA2Encoder

VJEPA2_PATH = "/home/diaa.abuhani/predictive_jepa_streaming_pilot/models/vjepa2-vitl-fpc64-256"


def eo_config(base: VJEPA2Config, patch: int = 8, img: int = 128, in_chans: int = 4, frames: int = 30) -> VJEPA2Config:
    cfg = VJEPA2Config.from_dict(base.to_dict())
    cfg.patch_size, cfg.crop_size, cfg.image_size = patch, img, img
    cfg.in_chans, cfg.frames_per_clip = in_chans, frames
    cfg._attn_implementation = "sdpa"
    return cfg


def resize_patch_kernel(w: torch.Tensor, new: int) -> torch.Tensor:
    """(D, C, t, p, p) -> (D, C, t, new, new) via w_new = R^T w with R = bilinear upsample new->p."""
    p = w.shape[-1]
    basis = torch.eye(new * new, dtype=torch.float64).reshape(-1, 1, new, new)
    R = F.interpolate(basis, size=(p, p), mode="bilinear", align_corners=False).reshape(new * new, p * p).T
    out = w.double().reshape(*w.shape[:-2], p * p) @ R  # (..., new*new)
    return out.reshape(*w.shape[:-2], new, new).to(w.dtype)


def adapt_patch_embed(w: torch.Tensor, patch: int) -> torch.Tensor:
    w = resize_patch_kernel(w, patch)                        # (D, 3, 2, 8, 8), channels R,G,B
    nir = 0.5 * (w[:, 0:1] + w[:, 1:2])
    return torch.cat([w, nir], dim=1)                        # (D, 4, 2, 8, 8)


class EOEncoder(nn.Module):
    def __init__(self, cfg: VJEPA2Config, grad_ckpt: bool = False):
        super().__init__()
        self.cfg = cfg
        self.enc = VJEPA2Encoder(cfg)
        self.grad_ckpt = grad_ckpt
        self.grid = cfg.crop_size // cfg.patch_size
        self.dim = cfg.hidden_size

    def forward(self, video: torch.Tensor, keep_idx: torch.Tensor | None = None) -> torch.Tensor:
        """video (B, T, C, H, W); keep_idx (B, N) token indices or None for all -> (B, N, D)."""
        x = self.enc.embeddings(video)                       # (B, T/2 * g * g, D)
        if keep_idx is not None:
            x = torch.gather(x, 1, keep_idx.unsqueeze(-1).expand(-1, -1, x.size(-1)))
        for layer in self.enc.layer:
            if self.grad_ckpt and self.training:
                x = checkpoint(layer, x, keep_idx, use_reentrant=False)[0]
            else:
                x = layer(x, keep_idx)[0]
        return self.enc.layernorm(x)


def load_pretrained(path: str = VJEPA2_PATH, patch: int = 8, img: int = 128, frames: int = 30,
                    grad_ckpt: bool = False):
    """Returns (EOEncoder, pretrained VJEPA2 predictor state dict, eo config)."""
    base = VJEPA2Model.from_pretrained(path, torch_dtype=torch.float32)
    cfg = eo_config(base.config, patch=patch, img=img, frames=frames)
    enc = EOEncoder(cfg, grad_ckpt=grad_ckpt)
    sd = {k[len("encoder."):]: v for k, v in base.state_dict().items() if k.startswith("encoder.")}
    key = "embeddings.patch_embeddings.proj.weight"
    sd[key] = adapt_patch_embed(sd[key], patch)
    enc.enc.load_state_dict(sd, strict=True)
    pred_sd = {k[len("predictor."):]: v for k, v in base.state_dict().items() if k.startswith("predictor.")}
    return enc, pred_sd, cfg
