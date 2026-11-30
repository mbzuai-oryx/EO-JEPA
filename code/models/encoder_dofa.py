"""Frozen DOFA ViT-B/16 encoder (github.com/zhu-xlab/DOFA, MIT; weights earthflow/DOFA DOFA_ViT_base_e100.pth,
CC-BY-4.0) with the EOEncoder interface: video (B, T, 4, 128, 128) -> tokens (B, T/2 * 256, 768).

DOFA's patch embedding is generated from each band's wavelength, so it takes exactly our 4 bands
(R, G, B, NIR = Sentinel-2 B04, B03, B02, B08 at 0.665, 0.56, 0.49, 0.842 um) with no zero-filled channels.
Inputs are the dataset's per-band standardised reflectance (DOFA expects per-band standardisation).
Each frame is bilinearly upsampled 128 -> 256 px (EarthNet2021's 20 m -> DOFA's 10 m pretraining GSD), so
patch 16 gives the same 16 x 16 token grid as the V-JEPA encoder; the checkpoint's 14 x 14 position embedding
is resized to 16 x 16 (bicubic). The two frames of each tubelet step are encoded separately and averaged.
Output: the final LayerNorm'd patch tokens (no CLS). Frozen by default; set_trainable(k) opens the last k blocks and
the final norm for fine-tuning (the earlier blocks run without gradients), as used with an EMA target copy.
"""
from __future__ import annotations

import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/nfs-stor/diaa.abuhani/eojepa/pylib")                     # timm (DOFA's ViT blocks)
from .dofa.dofa_v1 import vit_base_patch16  # noqa: E402

WAVELENGTHS_RGBN = (0.665, 0.56, 0.49, 0.842)        # um, in the dataset's R, G, B, NIR order
DOFA_CKPT = "/nfs-stor/diaa.abuhani/eojepa/weights/dofa/DOFA_ViT_base_e100.pth"


def _resize_pos(pos: torch.Tensor, grid: int) -> torch.Tensor:
    """Checkpoint patch position embedding (1, g0*g0, D) -> (1, grid*grid, D), bicubic (standard ViT resizing).
    DOFA's stored embedding is learned (not the fixed sin-cos its code comment suggests), so it is resized,
    not regenerated."""
    g0 = int(round(pos.size(1) ** 0.5))
    x = pos.reshape(1, g0, g0, -1).permute(0, 3, 1, 2)
    x = F.interpolate(x.float(), size=(grid, grid), mode="bicubic", align_corners=False)
    return x.permute(0, 2, 3, 1).reshape(1, grid * grid, -1)


class DOFAEncoder(nn.Module):
    def __init__(self, ckpt: str = DOFA_CKPT, img_px: int = 256, tubelet: int = 2, layers=None):
        super().__init__()
        self.vit = vit_base_patch16(num_classes=0, global_pool=False)
        sd = torch.load(ckpt, map_location="cpu")
        sd = sd.get("model", sd)
        self.vit.load_state_dict({k: v for k, v in sd.items() if k in self.vit.state_dict()}, strict=True)
        # layers: block indices whose patch tokens are concatenated (each layer-normed; the last block uses the
        # final norm), e.g. (3, 7, 11) -> 2304-d tokens that keep the finer detail of intermediate blocks
        self.layers = tuple(layers) if layers else None
        self.dim, self.img_px, self.tubelet = 768 * (len(self.layers) if self.layers else 1), img_px, tubelet
        grid = img_px // 16
        self.register_buffer("pos", _resize_pos(self.vit.pos_embed[:, 1:].detach(), grid), persistent=False)
        self.register_buffer("waves", torch.tensor(WAVELENGTHS_RGBN), persistent=False)
        for p in self.parameters():
            p.requires_grad_(False)

    n_trainable = 0

    def set_trainable(self, k: int):
        """Fine-tune the last k transformer blocks and the final norm; everything before stays frozen."""
        self.n_trainable = k
        for p in self.parameters():
            p.requires_grad_(False)
        for blk in self.vit.blocks[len(self.vit.blocks) - k:]:
            for p in blk.parameters():
                p.requires_grad_(True)
        if k > 0:
            for p in self.vit.norm.parameters():
                p.requires_grad_(True)
        return self

    def encode_frames(self, x: torch.Tensor) -> torch.Tensor:
        """x (N, 4, H, W) standardised -> (N, grid^2, D) final-norm patch tokens."""
        v = self.vit
        split = len(v.blocks) - self.n_trainable
        with torch.set_grad_enabled(torch.is_grad_enabled() and split == 0):
            x = F.interpolate(x.float(), size=(self.img_px, self.img_px), mode="bilinear", align_corners=False)
            t, _ = v.patch_embed(x, self.waves)
            t = t + self.pos.to(t.dtype)
            cls = (v.cls_token + v.pos_embed[:, :1, :]).expand(t.size(0), -1, -1)
            t = torch.cat([cls.to(t.dtype), t], 1)
            feats = []
            for i, blk in enumerate(v.blocks[:split]):
                t = blk(t)
                self._keep(feats, i, t)
        for i, blk in enumerate(v.blocks[split:], start=split):
            t = blk(t)
            self._keep(feats, i, t)
        last = v.norm(t)[:, 1:]
        if not self.layers:
            return last
        return torch.cat(feats + ([last] if len(v.blocks) - 1 in self.layers else []), -1)

    def _keep(self, feats, i, t):
        if self.layers and i in self.layers and i != len(self.vit.blocks) - 1:
            feats.append(F.layer_norm(t[:, 1:], (t.size(-1),)))

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        """video (B, T, 4, H, W) -> (B, T/tubelet * grid^2, D): tokens of each tubelet step, frames averaged."""
        B, T = video.shape[:2]
        tok = self.encode_frames(video.reshape(B * T, *video.shape[2:]))                # (B*T, P, D)
        tok = tok.reshape(B, T // self.tubelet, self.tubelet, tok.size(1), self.dim).mean(2)
        return tok.reshape(B, -1, self.dim)
