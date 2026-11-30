"""Stochastic latent head on the predictor (configurable).

mode "none" : deterministic predictor only.
mode "noise": a Gaussian latent z (B, z_dim) is projected and added to the future mask tokens.
              (Under a pure L1 loss the predictor may learn to ignore z; kept as the simple option.)
mode "flow" : small per-token rectified-flow head. Conditioned on the predictor hidden state h, it maps
              N(0, I) to the target-feature distribution: x_t = (1-t) z + t y, predicts v = y - z.
              Trained with a masked MSE flow loss alongside the main L1 loss; sampled with Euler steps.
mode "laplace": diagonal Laplace NLL scale head on top of the L1 mean (see LaplaceHead).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def t_embed(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t[..., None] * 1000 * f
    return torch.cat([a.sin(), a.cos()], -1)


class ResBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, x):
        return x + self.net(x)


class FlowHead(nn.Module):
    def __init__(self, cond_dim: int, out_dim: int = 1024, width: int = 512, depth: int = 3):
        super().__init__()
        self.width = width
        self.x_in = nn.Linear(out_dim, width)
        self.c_in = nn.Linear(cond_dim, width)
        self.t_in = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.blocks = nn.Sequential(*[ResBlock(width) for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, out_dim))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)

    def velocity(self, x, t, h):
        return self.out(self.blocks(self.x_in(x) + self.c_in(h) + self.t_in(t_embed(t, self.width))))

    def loss(self, h: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """h (B, N, dh), y (B, N, D) targets, w (B, N) validity weights."""
        z = torch.randn_like(y)
        t = torch.rand(y.shape[:2], device=y.device)
        xt = (1 - t[..., None]) * z + t[..., None] * y
        err = (self.velocity(xt, t, h) - (y - z)).pow(2).mean(-1)
        return (err * w).sum() / w.sum().clamp(min=1)

    @torch.no_grad()
    def sample(self, h: torch.Tensor, steps: int = 16) -> torch.Tensor:
        x = torch.randn(*h.shape[:2], self.out[1].out_features, device=h.device, dtype=h.dtype)
        for i in range(steps):
            t = torch.full(h.shape[:2], i / steps, device=h.device, dtype=h.dtype)
            x = x + self.velocity(x, t, h) / steps
        return x


class LaplaceHead(nn.Module):
    """mode "laplace": diagonal Laplace scale head, the probabilistic generalisation of L1.
    NLL = |y - mu| / b + log b per dim. mu is the L1-trained predictor output (detached, so the main
    L1 objective is unchanged); only the scale b is learned here, giving b -> E|y - mu| per token/dim.
    Samples: mu + Laplace(0, b), independent per dim and token."""

    def __init__(self, cond_dim: int, out_dim: int = 1024):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(cond_dim), nn.Linear(cond_dim, out_dim))
        nn.init.zeros_(self.net[1].weight)
        nn.init.constant_(self.net[1].bias, -0.5)  # b ~ 0.6, near the initial L1 error scale

    def log_b(self, h):
        return self.net(h).clamp(-7, 3)

    def loss(self, h: torch.Tensor, mu: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        lb = self.log_b(h).float()
        nll = ((y.float() - mu.detach().float()).abs() * torch.exp(-lb) + lb).mean(-1)
        return (nll * w).sum() / w.sum().clamp(min=1)

    @torch.no_grad()
    def sample(self, h: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        return mu + torch.distributions.Laplace(0.0, 1.0).sample(mu.shape).to(mu) * self.log_b(h).exp()
