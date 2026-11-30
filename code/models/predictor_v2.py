"""v2 forcing world model: V-JEPA 2-AC-style block-causal predictor over EO-VAE state tokens, driven by weather,
trained as a CRPS ensemble (AIFS-CRPS / FGN style).

Sequence, S <= 15 steps of 2 frames (10 days; monthly steps use the same layout):
    [a_1, d_1, x_1 (256)]  [a_2, d_2, x_2]  ...
  x_k  state tokens: the step's two EO-VAE frame tokens concatenated per grid cell (2 x 128 = 256-d), a cloudy frame's
       half zeroed; a cell with both frames cloudy gets the learned [CLD] vector. in_proj / proj of the pretrained
       V-JEPA 2 predictor are re-initialised for the 256-d state (its 12 x 384 blocks are kept).
  a_k  forcing (action) token: MLP of the step's weather statistics (data/greenearthnet.step_forcing), the transition
       k -> k + 1; dropped per clip with p_drop -> learned null token (no-weather ablation, guidance).
  d_k  date token: MLP of (sin, cos day of year, year offset, step length).
Attention is block-causal (step k sees steps <= k); RoPE time = k + 1, rows / cols for state tokens.
The output at the state tokens of step k is the prediction of step k + 1.

Ensemble: each member draws a noise vector per step (noise_dim); an MLP maps it to scale / shift of every LayerNorm
(norm1 / norm2 of the 12 blocks and the final norm), zero-initialised so training starts from the deterministic
pretrained predictor. All tokens of step k use step k's noise. Members differ only in their noise.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from transformers import VJEPA2Config

from .predictor import _hf_predictor
from .predictor_ac import GRID, _explicit_positions
from .weather import mlp


def _block(layer, x, pos, mask, m1, m2):
    """VJEPA2Layer.forward with noise-modulated LayerNorms; m1, m2 (B, N, 2d) scale | shift."""
    d = x.size(-1)
    h = layer.norm1(x)
    h = h * (1 + m1[..., :d]) + m1[..., d:]
    x = x + layer.drop_path(layer.attention(h, position_mask=pos, head_mask=mask)[0])
    h = layer.norm2(x)
    h = h * (1 + m2[..., :d]) + m2[..., d:]
    return x + layer.drop_path(layer.mlp(h))


class ForcingPredictor(nn.Module):
    def __init__(self, cfg: VJEPA2Config, pred_sd: dict | None = None, state_dim: int = 256, forcing_dim: int = 187,
                 date_dim: int = 4, p_drop: float = 0.15, noise_dim: int = 32, grad_ckpt: bool = True):
        super().__init__()
        cfg = VJEPA2Config.from_dict({**cfg.to_dict(), "hidden_size": state_dim})
        cfg._attn_implementation = "sdpa"
        hf = _hf_predictor(cfg, pred_sd)                                   # re-initialises in_proj / proj only
        for layer in hf.layer:
            layer.attention.get_position_ids = _explicit_positions.__get__(layer.attention)
        d = cfg.pred_hidden_size
        self.d, self.P, self.state_dim, self.noise_dim = d, GRID * GRID, state_dim, noise_dim
        self.p_drop, self.grad_ckpt = p_drop, grad_ckpt
        self.in_proj, self.layers, self.norm, self.out_proj = hf.embeddings.predictor_embeddings, hf.layer, hf.layernorm, hf.proj
        self.cld = nn.Parameter(torch.zeros(state_dim))
        self.type_emb = nn.Parameter(torch.zeros(3, d))
        nn.init.trunc_normal_(self.type_emb, std=0.02)
        self.f_act, self.f_date = mlp(forcing_dim, d), mlp(date_dim, d)
        self.null = nn.Parameter(torch.zeros(d))
        self.n_norms = 2 * len(self.layers) + 1
        self.noise = nn.Sequential(nn.Linear(noise_dim, d), nn.GELU(), nn.Linear(d, self.n_norms * 2 * d))
        nn.init.zeros_(self.noise[2].weight); nn.init.zeros_(self.noise[2].bias)

    # ---------------------------------------------------------------- helpers
    def keep(self, B, device, force=None):
        """Per-clip action keep mask (B, 1, 1): force True / False, else dropout in training."""
        if force is not None:
            return torch.full((B, 1, 1), float(force), device=device)
        if not self.training or self.p_drop == 0:
            return torch.ones(B, 1, 1, device=device)
        return (torch.rand(B, 1, 1, device=device) >= self.p_drop).float()

    def layout(self, S, device):
        P, L = self.P, 2 + self.P
        g = torch.arange(P, device=device)
        row, col = g // GRID, g % GRID
        t = torch.arange(S, device=device)
        z2 = torch.zeros(S, 2, device=device, dtype=torch.long)
        pos = torch.stack([(t[:, None] + 1).expand(S, L).reshape(-1),
                           torch.cat([z2, row.expand(S, P)], 1).reshape(-1),
                           torch.cat([z2, col.expand(S, P)], 1).reshape(-1)])
        blk = (t[:, None] + 1).expand(S, L).reshape(-1)
        zi = (t[:, None] * L + 2 + g[None]).reshape(-1)
        return pos, (blk[None, :] <= blk[:, None])[None, None], zi

    # ---------------------------------------------------------------- forward
    def forward(self, x, ok, forcing, date, eps, keep):
        """x (B, S, 256, state_dim) state tokens (cloudy frame halves already zeroed); ok (B, S, 256) bool (at least one
        clear frame); forcing (B, >=S, F); date (B, >=S, 4); eps (B, >=S, noise_dim); keep (B, 1, 1).
        Returns the prediction of steps 2..S+1: (B, S, 256, state_dim)."""
        B, S, P, _ = x.shape
        a = keep * self.f_act(forcing[:, :S]) + (1 - keep) * self.null
        dt = self.f_date(date[:, :S])
        st = self.in_proj(torch.where(ok[..., None], x, self.cld.to(x.dtype)))
        seq = torch.cat([(a + self.type_emb[0])[:, :, None], (dt + self.type_emb[1])[:, :, None],
                         st + self.type_emb[2]], 2).reshape(B, S * (P + 2), self.d)
        pos, mask, zi = self.layout(S, x.device)
        mod = self.noise(eps[:, :S]).view(B, S, 1, self.n_norms, 2 * self.d)
        mod = mod.expand(B, S, P + 2, self.n_norms, 2 * self.d).reshape(B, S * (P + 2), self.n_norms, 2 * self.d)
        h = seq
        for i, layer in enumerate(self.layers):
            m1, m2 = mod[:, :, 2 * i], mod[:, :, 2 * i + 1]
            if self.grad_ckpt and self.training:
                h = checkpoint(_block, layer, h, pos, mask, m1, m2, use_reentrant=False)
            else:
                h = _block(layer, h, pos, mask, m1, m2)
        mf = mod[:, zi, -1]
        h = self.norm(h[:, zi])
        h = h * (1 + mf[..., :self.d]) + mf[..., self.d:]
        return self.out_proj(h).reshape(B, S, P, self.state_dim)

    @torch.no_grad()
    def rollout(self, x_ctx, ok_ctx, forcing, date, eps, n_future: int, use_cond: bool | None = True,
                cfg_scale: float = 1.0):
        """Autoregressive forecast of one member per batch row. x_ctx (B, C, 256, state_dim); eps (B, C + n_future, nd)
        (a member's noise, fixed along its trajectory). cfg_scale != 1: weather guidance u + w (c - u), u = the same
        member with the forcing switched off, from the same guided history. Returns (B, n_future, 256, state_dim)."""
        B = x_ctx.size(0)
        x, ok, outs = x_ctx, ok_ctx, []
        kc = self.keep(B, x.device, use_cond)
        for _ in range(n_future):
            nxt = self(x, ok, forcing, date, eps, kc)[:, -1]
            if cfg_scale != 1.0:
                u = self(x, ok, forcing, date, eps, self.keep(B, x.device, False))[:, -1]
                nxt = u + cfg_scale * (nxt - u)
            outs.append(nxt)
            x = torch.cat([x, nxt[:, None].to(x.dtype)], 1)
            ok = torch.cat([ok, torch.ones_like(ok[:, :1])], 1)
        return torch.stack(outs, 1)


def fair_crps(xm, y, w):
    """Fair CRPS of an M-member ensemble, per scalar dimension, averaged over dims and weighted tokens.
    xm (M, B, ..., C), y (B, ..., C), w (B, ...). Returns (crps, ensemble-mean L1, mean pairwise spread)."""
    M = xm.size(0)
    skill = (xm - y[None]).abs().mean(0)                                      # mean_m |x_m - y|
    pair = sum((xm[i] - xm[j]).abs() for i in range(M) for j in range(i + 1, M))
    spread = pair / (M * (M - 1))                                             # = sum_{m != m'} |.| / (2 M (M - 1))
    crps = (skill - spread).mean(-1)
    W = w.sum().clamp(min=1)
    l1 = (xm.mean(0) - y).abs().mean(-1)
    return (crps * w).sum() / W, (l1 * w).sum() / W, (spread.mean(-1) * w).sum() / W
