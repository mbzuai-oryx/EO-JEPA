"""Light NDVI read-out from EO-VAE frame tokens (no pixel decoder): (N, 256, 128) tokens on the 16 x 16 grid ->
(N, 128, 128) NDVI. Two 3 x 3 / 1 x 1 convolutions on the token grid (one-token neighbourhood), then each token emits
its 8 x 8 pixels (pixel shuffle). Trained on forecast member tokens (scripts/gen/eval_v2_gen.py --train_head)."""
from __future__ import annotations

import torch
import torch.nn as nn


class NDVIHead(nn.Module):
    def __init__(self, dim: int = 128, width: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(dim, width, 3, padding=1), nn.GELU(), nn.Conv2d(width, width, 1), nn.GELU(),
                                 nn.Conv2d(width, 64, 1), nn.PixelShuffle(8))

    def forward(self, tok):
        x = tok.float().transpose(1, 2).reshape(tok.size(0), -1, 16, 16)
        return torch.tanh(self.net(x)[:, 0])
