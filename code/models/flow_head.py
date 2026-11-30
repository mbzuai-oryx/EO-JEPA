"""Probabilistic EO-VAE token head: conditional flow matching (rectified flow) over the tokens of one step.

The block-causal predictor gives a hidden state h (B, 256, d) per grid cell for the next step; this head models
p(tokens of the next step | h) instead of regressing their mean. A deterministic L1 forecast is the conditional median
per token, which under timing / placement uncertainty is a flattened compromise (a mistimed drop is penalised twice
by MAE metrics, a hedged one misses the drop size). Samples keep realistic, spatially coherent changes; the median
of several samples is the MAE-optimal single forecast.

Model: x_t = (1 - t) x0 + t x1 (x0 ~ N(0, I), x1 = true tokens, 2 frames x 128 per cell), the network predicts the
velocity x1 - x0 from (x_t, t, h) with a few transformer layers ACROSS the 256 cells (so a sampled drop is coherent
in space, not independent noise per cell). Loss: MSE on the velocity, per frame weighted by cloud-free validity.
Sampling: Euler integration from noise in `steps` steps.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def t_embed(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    f = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device) / half)
    a = t[:, None].float() * 1000.0 * f[None]
    return torch.cat([a.sin(), a.cos()], -1)


class FlowHead(nn.Module):
    def __init__(self, x_dim: int, cond_dim: int, width: int = 384, depth: int = 4, heads: int = 6, n_cells: int = 256):
        super().__init__()
        self.x_dim, self.width = x_dim, width
        self.x_in = nn.Linear(x_dim, width)
        self.c_in = nn.Sequential(nn.LayerNorm(cond_dim), nn.Linear(cond_dim, width))
        self.t_in = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.pos = nn.Parameter(torch.zeros(1, n_cells, width))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, x_dim))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)

    def forward(self, x_t, t, h):
        """x_t (N, 256, x_dim), t (N,), h (N, 256, cond_dim) -> velocity (N, 256, x_dim)."""
        y = self.x_in(x_t) + self.c_in(h) + self.t_in(t_embed(t, self.width))[:, None] + self.pos
        return self.out(self.blocks(y))

    def loss(self, h, x1, w):
        """h (N, 256, c), x1 (N, 256, x_dim) true tokens, w (N, 256, x_dim) weights (0 for cloudy frames)."""
        x0 = torch.randn_like(x1)
        t = torch.rand(x1.size(0), device=x1.device)
        xt = (1 - t)[:, None, None] * x0 + t[:, None, None] * x1
        v = self.forward(xt, t, h)
        return (((v.float() - (x1 - x0)) ** 2) * w).sum() / w.sum().clamp(min=1)

    @torch.no_grad()
    def sample(self, h, steps: int = 16):
        """h (N, 256, c) -> one sample of the tokens (N, 256, x_dim) per row (Euler from noise)."""
        x = torch.randn(h.size(0), h.size(1), self.x_dim, device=h.device, dtype=h.dtype)
        dt = 1.0 / steps
        for k in range(steps):
            t = torch.full((h.size(0),), k * dt, device=h.device)
            x = x + dt * self.forward(x, t, h).to(x.dtype)
        return x
