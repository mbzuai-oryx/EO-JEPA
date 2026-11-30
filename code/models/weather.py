"""EO-WM weather conditioning, ported to the token grid (15 temporal slots x 16 x 16).

c_clim    (B, 15, d)          climatology; added once at the predictor input tokens
c_spatial (B, 15, 256, d) = c_vis + c_dem + c_time + c_anom + c_stress
  c_vis    per-patch summary of the encoded context (valid-token mean over context slots)
  c_dem    DEM patch embedding (8x8 conv)
  c_time   day-of-year (sin/cos), slot index, location (lat, sin/cos lon)
  c_anom   standardised E-OBS anomalies: the "anomaly branch", zeroed per sample with p = p_drop
           in training (anomaly-CFG); climatology and all other inputs are always kept
  c_stress heat / water / compound stress tokens
All per-frame features are averaged over each tubelet (2 frames) to match the temporal tokens.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def tubelet_mean(x: torch.Tensor, tubelet: int = 2) -> torch.Tensor:
    """(B, T, F) -> (B, T/tubelet, F)."""
    B, T, Fd = x.shape
    return x.reshape(B, T // tubelet, tubelet, Fd).mean(2)


def mlp(i: int, d: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, d), nn.GELU(), nn.Linear(d, d))


class WeatherConditioner(nn.Module):
    def __init__(self, d: int, enc_dim: int = 1024, n_slots: int = 15, n_ctx_slots: int = 5,
                 patch: int = 8, p_drop: float = 0.15):
        super().__init__()
        self.n_slots, self.n_ctx_slots, self.p_drop = n_slots, n_ctx_slots, p_drop
        self.clim = mlp(5, d)
        self.anom = mlp(5, d)
        self.stress = mlp(3, d)
        self.time = mlp(2 + 3, d)          # doy sin/cos + lat, lon sin/cos
        self.slot = nn.Embedding(n_slots, d)
        self.dem = nn.Conv2d(1, d, patch, patch)
        self.vis = nn.Sequential(nn.LayerNorm(enc_dim), nn.Linear(enc_dim, d))

    def keep_anomaly(self, B: int, device, force: bool | None = None) -> torch.Tensor:
        """(B, 1, 1) mask: 1 keeps the anomaly branch. force=False drops it for everyone (CFG uncond)."""
        if force is not None:
            return torch.full((B, 1, 1), float(force), device=device)
        if not self.training or self.p_drop == 0:
            return torch.ones(B, 1, 1, device=device)
        return (torch.rand(B, 1, 1, device=device) >= self.p_drop).float()

    def forward(self, batch: dict, ctx_tokens: torch.Tensor, ctx_valid: torch.Tensor,
                use_anomaly: bool | None = None):
        """ctx_tokens (B, n_ctx_slots*256, D) encoder output; ctx_valid (B, n_ctx_slots*256) bool.
        Returns c_clim (B, S, d), c_spatial (B, S, P, d)."""
        B = ctx_tokens.size(0)
        dev = ctx_tokens.device
        clim = tubelet_mean(batch["clim"])
        anom = tubelet_mean(batch["anom"])
        stress = tubelet_mean(batch["stress"])
        ang = 2 * math.pi * batch["doy"] / 365.25
        doy = tubelet_mean(torch.stack([ang.sin(), ang.cos()], -1))           # (B, S, 2)
        lat = torch.deg2rad(batch["latlon"][:, 0])
        lon = torch.deg2rad(batch["latlon"][:, 1])
        loc = torch.stack([lat, lon.sin(), lon.cos()], -1)[:, None].expand(-1, self.n_slots, -1)

        c_clim = self.clim(clim)
        keep = self.keep_anomaly(B, dev, use_anomaly)
        c_temporal = (self.time(torch.cat([doy, loc], -1)) + self.slot.weight[None]
                      + self.stress(stress) + keep * self.anom(anom))           # (B, S, d)

        c_dem = self.dem(batch["dem"]).flatten(2).transpose(1, 2)              # (B, P, d)
        P = c_dem.size(1)
        tok = ctx_tokens.reshape(B, self.n_ctx_slots, P, -1)
        w = ctx_valid.reshape(B, self.n_ctx_slots, P, 1).float()
        vis = (tok * w).sum(1) / w.sum(1).clamp(min=1.0)                       # (B, P, D) valid-token mean
        c_vis = self.vis(vis)

        c_spatial = (c_vis + c_dem)[:, None] + c_temporal[:, :, None]           # (B, S, P, d)
        return c_clim, c_spatial
