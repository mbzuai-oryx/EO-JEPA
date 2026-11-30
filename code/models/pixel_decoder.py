"""Pixel read-outs on frozen latent tokens (evaluation only; nothing flows back into the world model).

Tokens (B, S*256, D) on the (S, 16, 16) grid, each covering a t-frame x 8 x 8 tubelet (t = 2, or 1 for
per-frame latents), are mapped to standardised R,G,B,NIR pixels (B, tS, 4, 128, 128).
  LinearProbe  : LayerNorm + one linear map per token -> its 2x4x8x8 pixels. No spatial mixing.
  TokenDecoder : linear in, learned slot/space position embeddings, a few transformer blocks with joint
                 attention over all tokens, linear out per token (the MAE-style light decoder).
"""
from __future__ import annotations

import torch
import torch.nn as nn

TUBELET, PATCH, CH, GRID = 2, 8, 4, 16


def unpatchify(x: torch.Tensor, n_slots: int, tubelet: int = TUBELET) -> torch.Tensor:
    """(B, S*G*G, t*C*p*p) -> (B, S*t, C, G*p, G*p)."""
    B = x.size(0)
    x = x.reshape(B, n_slots, GRID, GRID, tubelet, CH, PATCH, PATCH)
    x = x.permute(0, 1, 4, 5, 2, 6, 3, 7)                     # B S t C Gh p Gw p
    return x.reshape(B, n_slots * tubelet, CH, GRID * PATCH, GRID * PATCH)


class LinearProbe(nn.Module):
    def __init__(self, in_dim: int = 1024, n_slots: int = 10, tubelet: int = TUBELET):
        super().__init__()
        self.n_slots, self.tubelet = n_slots, tubelet
        self.norm = nn.LayerNorm(in_dim)
        self.out = nn.Linear(in_dim, tubelet * CH * PATCH * PATCH)

    def forward(self, tok):
        return unpatchify(self.out(self.norm(tok)), self.n_slots, self.tubelet)


class TokenDecoder(nn.Module):
    def __init__(self, in_dim: int = 1024, n_slots: int = 10, d: int = 512, depth: int = 4, heads: int = 8,
                 tubelet: int = TUBELET):
        super().__init__()
        self.n_slots, self.tubelet = n_slots, tubelet
        self.inp = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d))
        self.pos_slot = nn.Parameter(torch.zeros(n_slots, 1, d))
        self.pos_space = nn.Parameter(torch.zeros(1, GRID * GRID, d))
        nn.init.trunc_normal_(self.pos_slot, std=0.02)
        nn.init.trunc_normal_(self.pos_space, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, tubelet * CH * PATCH * PATCH))

    def forward(self, tok):
        x = self.inp(tok) + (self.pos_slot + self.pos_space).flatten(0, 1)[None]
        return unpatchify(self.out(self.blocks(x)), self.n_slots, self.tubelet)
