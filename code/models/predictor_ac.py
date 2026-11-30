"""EO-JEPA-AC: V-JEPA 2-AC-style action-conditioned predictor on the EarthNet2021 token grid.

Sequence (per clip, S <= 15 steps of 2 frames = 10 days; z tokens are layer-normed per-step encoder features):
    [prefix (tessera only): 256 Tessera tokens]  [c1_1, c2_1, z_1 (256)]  [c1_2, c2_2, z_2]  ...
Conditioning variants share everything else. The action c1 at step k describes the transition k -> k+1,
i.e. the days between the last frame of step k and the last frame of step k+1 (as in V-JEPA 2-AC):
    cond = "meteo"   : c1 = action  MeteoEncoder(raw daily E-OBS field, 5 vars x 40 x 40, days of the transition)
                       c2 = state   f_s(day of year 2 + year 1 + location 3)
                       One learned driver input instead of hand-made climatology / anomaly / stress features.
    cond = "weather" : c1 = action  f_a(E-OBS anomalies 5 + stress 3 of step k+1)  (hand-made features; fallback)
                       c2 = state   f_s(climatology 5 + day of year 2 + location 3)
    cond = "meteo_tessera": c1 = action MeteoEncoder (as "meteo"), c2 = state (as "meteo"), plus the Tessera prefix
                       below as land-regime context; action and prefix are dropped independently (p_drop each),
                       so each one's contribution can be measured separately
    cond = "tessera" : c1 = date    f_date(day of year 2 + year 1)
                       c2 = location f_loc(lat, sin lon, cos lon)
                       prefix = Tessera v1 embedding of the previous year, pooled to the 16x16 token grid,
                                one token per patch (dropped with p_drop -> null; missing -> null)
The action (weather, meteo) or the Tessera prefix is dropped per clip with p_drop -> null (CFG).
z tokens: cloudy (token-valid False) tokens are replaced by a learned [CLD] vector before the input
projection; the DEM patch embedding is added to every z token.
Attention is block-causal: a token of step k attends to the prefix and to steps <= k.
RoPE: z and prefix tokens get 3D (time, row, col); c1/c2 tokens get time only (row = col = 0 is the identity
rotation). Step k has time k + 1; the prefix has time 0. The output at the z tokens of step k predicts step k+1.
"""
from __future__ import annotations

import math
import types

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from transformers import VJEPA2Config

from .flow_head import FlowHead
from .latent_head import LaplaceHead
from .predictor import _hf_predictor
from .weather import mlp, tubelet_mean

GRID = 16


def _explicit_positions(self, x, masks=None):
    """Replacement for VJEPA2RopeAttention.get_position_ids: masks is a (3, N) tensor of (time, row, col)."""
    return masks[0], masks[1], masks[2]


class MeteoEncoder(nn.Module):
    """Raw daily meteorology -> one action token per step.
    Input (B, hist + 150 days, V, 40, 40) standardised meteorology around the cube (E-OBS, optionally with
    ERA5-Land radiation / air dryness / soil water and 90 antecedent days; the field is centred on the cube). A per-day conv stem keeps where rain/heat falls relative to the cube (flattened
    5x5 map, no global pooling); a causal temporal conv over days adds short memory; each step's token
    pools (mean + max) the days of its transition window, so heat-wave peaks and dry spells survive."""

    def __init__(self, n_vars: int, d: int, width: int = 128, days_per_step: int = 10, first_day: int = 10,
                 hist_days: int = 0):
        super().__init__()
        self.dps, self.first, self.hist = days_per_step, first_day, hist_days
        self.stem = nn.Sequential(
            nn.Conv2d(n_vars, 32, 3, 2, 1), nn.GELU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(),
            nn.Conv2d(64, 64, 3, 2, 1), nn.GELU(),                       # 40 -> 5
            nn.Flatten(), nn.Linear(64 * 5 * 5, width))
        self.tconv = nn.ModuleList([nn.Conv1d(width, width, 7) for _ in range(2)])
        self.out = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, d))

    def forward(self, meso: torch.Tensor, S: int) -> torch.Tensor:
        B, T = meso.shape[:2]
        f = self.stem(meso.flatten(0, 1).float()).view(B, T, -1).transpose(1, 2)    # (B, W, T)
        for conv in self.tconv:
            f = f + nn.functional.gelu(conv(nn.functional.pad(f, (6, 0))))           # causal in days
        f = f.transpose(1, 2)                                                        # (B, T, W)
        toks = []
        for k in range(S):
            # step k covers the transition k -> k+1; step 0 also summarises the context start and any
            # antecedent days, so no day before the first transition is dropped
            a = 0 if k == 0 else self.hist + self.first + k * self.dps
            b = min(self.hist + self.first + (k + 1) * self.dps, T)
            w = f[:, a:b] if b > a else f[:, -1:]
            toks.append(torch.cat([w.mean(1), w.amax(1)], -1))
        return self.out(torch.stack(toks, 1))                                        # (B, S, d)


class ACPredictor(nn.Module):
    def __init__(self, cfg: VJEPA2Config, pred_sd: dict | None = None, cond: str = "weather", n_steps: int = 15,
                 p_drop: float = 0.15, latent: str = "laplace", tessera_dim: int = 128, meso_vars: int = 5,
                 meso_hist_days: int = 0, grad_ckpt: bool = False, vae_dim: int = 0, use_location: bool = True,
                 p_drop_static: float = 0.0, vae_flow: bool = False, anchor: str = "", p_drop_anchor: float = 0.15):
        super().__init__()
        assert cond in ("weather", "meteo", "meteo_tessera", "tessera")
        hf = _hf_predictor(cfg, pred_sd)
        d, D = cfg.pred_hidden_size, cfg.hidden_size
        self.d, self.D, self.P = d, D, GRID * GRID
        self.cond, self.n_steps, self.p_drop, self.grad_ckpt = cond, n_steps, p_drop, grad_ckpt
        self.in_proj, self.layers, self.norm, self.out_proj = hf.embeddings.predictor_embeddings, hf.layer, hf.layernorm, hf.proj
        for layer in self.layers:
            layer.attention.get_position_ids = types.MethodType(_explicit_positions, layer.attention)
        self.cld = nn.Parameter(torch.zeros(D))                         # replaces cloudy input tokens
        self.dem = nn.Conv2d(1, d, 8, 8)
        self.type_emb = nn.Parameter(torch.zeros(4, d))                 # c1, c2, z, prefix
        nn.init.trunc_normal_(self.type_emb, std=0.02)
        if cond == "weather":
            self.f1, self.f2 = mlp(5 + 3, d), mlp(5 + 2 + 3, d)
        elif cond in ("meteo", "meteo_tessera"):
            # state = date (day of year 2 + year 1) [+ location 3 unless use_location is False: then Tessera and the
            # DEM carry the place, and raw coordinates cannot be memorised per region]
            self.f1, self.f2 = MeteoEncoder(meso_vars, d, hist_days=meso_hist_days), mlp(3 + 3 * use_location, d)
            if cond == "meteo_tessera":
                self.tes = nn.Sequential(nn.LayerNorm(tessera_dim), nn.Linear(tessera_dim, d))
                self.null_tes = nn.Parameter(torch.zeros(d))            # dropped / missing Tessera token
        else:
            self.f1, self.f2 = mlp(2 + 1, d), mlp(3, d)
            self.tes = nn.Sequential(nn.LayerNorm(tessera_dim), nn.Linear(tessera_dim, d))
        self.null = nn.Parameter(torch.zeros(d))                        # dropped action / Tessera token
        self.use_location = use_location
        # static-input dropout (p_drop_static > 0): the date (state) token and the DEM embedding are each dropped per
        # clip with this probability during training, so each one can be ablated at evaluation (use_date / use_dem)
        self.p_static = p_drop_static
        if p_drop_static:
            self.null_state = nn.Parameter(torch.zeros(d))
        # hybrid target: each step also carries the EO-VAE tokens of its 2 frames (2 x vae_dim per grid cell), embedded
        # and added to the encoder token on input, and predicted by a second head (decodable to pixels)
        self.vae_dim = vae_dim
        if vae_dim:
            self.in_vae = nn.Sequential(nn.LayerNorm(2 * vae_dim), nn.Linear(2 * vae_dim, d))
            self.out_vae = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * vae_dim))
        # probabilistic EO-VAE head (models/flow_head.py): samples the next step's tokens given the hidden state;
        # the deterministic out_vae head stays (it feeds the rollout passes in training and is the L1 baseline)
        self.flow = FlowHead(2 * vae_dim, d) if vae_dim and vae_flow else None
        # prior-year anchor (scripts/pair_anchors.py): the EO-VAE tokens of the same window at the same time of year in
        # another year, for the step being predicted. "input": added to the step token; "residual": also the base of
        # the EO-VAE prediction, so the head predicts the departure from the anchor. Dropped per clip with p_drop_anchor.
        assert anchor in ("", "input", "residual") and (not anchor or vae_dim), "anchors need the hybrid EO-VAE stream"
        self.anchor, self.p_anchor = anchor, p_drop_anchor
        if anchor:
            self.anc_norm = nn.LayerNorm(2 * vae_dim)
            self.anc_proj = nn.Linear(2 * vae_dim + 2, d)
        self.latent = latent
        if latent == "laplace":
            self.scale = LaplaceHead(d, D)

    # ---------------------------------------------------------------- conditioning
    def keep(self, B, device, force, p=None):
        p = self.p_drop if p is None else p
        if force is not None:
            return torch.full((B, 1, 1), float(force), device=device)
        if not self.training or p == 0:
            return torch.ones(B, 1, 1, device=device)
        return (torch.rand(B, 1, 1, device=device) >= p).float()

    def cond_tokens(self, batch, S, use_cond, use_tessera=None, use_date=None):
        """c1, c2 (B, S, d) and the optional prefix (B, 256, d)."""
        B, dev = batch["video"].size(0), batch["video"].device
        keep = self.keep(B, dev, use_cond)
        ang = 2 * math.pi * batch["doy"] / 365.25
        doy = tubelet_mean(torch.stack([ang.sin(), ang.cos()], -1))[:, :S]                  # (B, S, 2)
        lat = torch.deg2rad(batch["latlon"][:, 0])
        lon = torch.deg2rad(batch["latlon"][:, 1])
        loc = torch.stack([lat, lon.sin(), lon.cos()], -1)[:, None].expand(-1, S, -1)      # (B, S, 3)
        prefix = None
        year = ((batch["year"] - 2018.0) / 2.0)[:, None, None].expand(-1, S, 1)
        if self.cond == "weather":
            act = torch.cat([tubelet_mean(batch["anom"]), tubelet_mean(batch["stress"])], -1)    # (B, 15, 8)
            act = torch.cat([act[:, 1:], act[:, -1:]], 1)[:, :S]          # step k carries step k+1's weather
            c1 = keep * self.f1(act) + (1 - keep) * self.null
            c2 = self.f2(torch.cat([tubelet_mean(batch["clim"])[:, :S], doy, loc], -1))
        elif self.cond in ("meteo", "meteo_tessera"):
            c1 = keep * self.f1(batch["meso"], S) + (1 - keep) * self.null
            c2 = self.f2(torch.cat([doy, year, loc] if self.use_location else [doy, year], -1))
            if self.p_static:
                kd = self.keep(B, dev, use_date, self.p_static)
                c2 = kd * c2 + (1 - kd) * self.null_state
            if self.cond == "meteo_tessera":                              # independent dropout of the land context
                keep_t = self.keep(B, dev, use_cond if use_tessera is None else use_tessera)
                ok = (batch["tessera_valid"] >= 0.5).float()[..., None] * keep_t              # (B, 256, 1)
                prefix = ok * self.tes(batch["tessera"]) + (1 - ok) * self.null_tes
        else:
            c1 = self.f1(torch.cat([doy, year], -1))
            c2 = self.f2(loc)
            ok = (batch["tessera_valid"] >= 0.5).float()[..., None] * keep                  # (B, 256, 1)
            prefix = ok * self.tes(batch["tessera"]) + (1 - ok) * self.null
        return c1, c2, prefix

    def anchor_next(self, batch, S, use_anchor=None):
        """Anchor of the step each input step predicts (step k carries step k+1's anchor, like the action):
        tokens (B, S, 256, 2C) zeroed where missing / dropped, and per-frame availability (B, S, 256, 2)."""
        a, ok = batch["anchor"].float(), batch["anchor_ok"].float()           # (B, 30, 256, C), (B, 30, 256)
        B, T, P, C = a.shape
        a = a.view(B, T // 2, 2, P, C).permute(0, 1, 3, 2, 4)
        ok = ok.view(B, T // 2, 2, P).permute(0, 1, 3, 2)
        a = torch.cat([a[:, 1:], torch.zeros_like(a[:, :1])], 1)[:, :S]
        ok = torch.cat([ok[:, 1:], torch.zeros_like(ok[:, :1])], 1)[:, :S]
        ok = ok * self.keep(B, a.device, use_anchor, self.p_anchor)[..., None]
        return (a * ok[..., None]).flatten(-2), ok

    # ---------------------------------------------------------------- layout
    def layout(self, S, has_prefix, device):
        """Positions (3, N), block-causal mask (1, 1, N, N) bool, and indices of the z tokens (S*256,)."""
        P, L = self.P, 2 + self.P
        g = torch.arange(P, device=device)
        row, col = g // GRID, g % GRID
        t = torch.arange(S, device=device)
        step_t = (t[:, None] + 1).expand(S, L)
        step_r = torch.cat([torch.zeros(S, 2, device=device, dtype=torch.long), row.expand(S, P)], 1)
        step_c = torch.cat([torch.zeros(S, 2, device=device, dtype=torch.long), col.expand(S, P)], 1)
        blk = (t[:, None] + 1).expand(S, L).reshape(-1)
        pos = torch.stack([step_t.reshape(-1), step_r.reshape(-1), step_c.reshape(-1)])
        zi = (t[:, None] * L + 2 + g[None]).reshape(-1)
        if has_prefix:
            pos = torch.cat([torch.stack([torch.zeros_like(g), row, col]), pos], 1)
            blk = torch.cat([torch.zeros(P, device=device, dtype=torch.long), blk])
            zi = zi + P
        mask = (blk[None, :] <= blk[:, None])[None, None]
        return pos, mask, zi

    # ---------------------------------------------------------------- forward
    def forward(self, batch, z, z_valid, use_cond: bool | None = None, use_tessera: bool | None = None, zv=None,
                use_dem: bool | None = None, use_date: bool | None = None, use_anchor: bool | None = None):
        """z (B, S, 256, D) layer-normed step features (true or predicted); z_valid (B, S, 256) bool.
        Returns pred (B, S, 256, D): prediction of step k+1 from steps <= k, and hidden h (B, S, 256, d).
        Hybrid (vae_dim > 0 and zv (B, S, 256, 2 * vae_dim) given): also the EO-VAE token prediction (same shape as zv)."""
        B, S, P, D = z.shape
        c1, c2, prefix = self.cond_tokens(batch, S, use_cond, use_tessera, use_date)
        zin = torch.where(z_valid[..., None], z, self.cld.to(z.dtype))
        dem = self.dem(batch["dem"]).flatten(2).transpose(1, 2)
        if self.p_static:
            dem = dem * self.keep(B, z.device, use_dem, self.p_static)
        zt = self.in_proj(zin) + dem[:, None] + self.type_emb[2]
        hybrid = self.vae_dim and zv is not None
        if hybrid:                                                      # cloudy tokens keep the [CLD] path only
            zt = zt + self.in_vae(zv.to(zt.dtype)) * z_valid[..., None].to(zt.dtype)
        an = None
        if self.anchor:                                                 # no anchors in the batch = all missing
            if "anchor" in batch:
                an, aok = self.anchor_next(batch, S, use_anchor)
            else:
                an = zt.new_zeros(B, S, P, 2 * self.vae_dim); aok = zt.new_zeros(B, S, P, 2)
            has = (aok.sum(-1, keepdim=True) > 0).to(zt.dtype)
            zt = zt + self.anc_proj(torch.cat([self.anc_norm(an.to(zt.dtype)) * has, aok.to(zt.dtype)], -1))
        x = torch.cat([(c1 + self.type_emb[0])[:, :, None], (c2 + self.type_emb[1])[:, :, None], zt], 2)
        x = x.reshape(B, S * (P + 2), self.d)
        if prefix is not None:
            x = torch.cat([prefix + self.type_emb[3], x], 1)
        pos, mask, zi = self.layout(S, prefix is not None, z.device)
        for layer in self.layers:
            if self.grad_ckpt and self.training:
                x = checkpoint(layer, x, pos, mask, use_reentrant=False)[0]
            else:
                x = layer(x, pos, mask)[0]
        h = self.norm(x[:, zi]).reshape(B, S, P, self.d)
        if hybrid:
            pv = self.out_vae(h)
            if self.anchor == "residual":                               # departure from the prior-year anchor
                pv = pv + an.to(pv.dtype)
            return self.out_proj(h), h, pv
        return self.out_proj(h), h

    @torch.no_grad()
    def rollout(self, batch, z_ctx, v_ctx, n_future: int, use_cond: bool | None = True, cfg_scale: float = 1.0,
                return_hidden: bool = False, use_tessera: bool | None = None, zv_ctx=None,
                use_dem: bool | None = None, use_date: bool | None = None, uncond: dict | None = None,
                sample: bool = False, flow_steps: int = 16, use_anchor: bool | None = None):
        """Autoregressive forecast. z_ctx (B, C, 256, D), v_ctx (B, C, 256). Returns (B, n_future, 256, D),
        plus the predictor hidden states (B, n_future, 256, d) of each predicted step if return_hidden
        (what the Laplace head reads). cfg_scale != 1 applies conditioning guidance at every step: u + w (c - u),
        where u is the prediction with the inputs in `uncond` switched off (default: use_cond=False, i.e. the
        action, and for meteo_tessera the Tessera prefix too unless use_tessera is given) from the same guided history.
        Hybrid: with zv_ctx (B, C, 256, 2 * vae_dim) the EO-VAE tokens are rolled out (and guided) too and returned as
        (z forecast, EO-VAE forecast (B, n_future, 256, 2 * vae_dim)). sample=True draws each step's EO-VAE tokens from
        the flow head (flow_steps Euler steps) and feeds the sample back: one stochastic future per call."""
        z, v, zv = z_ctx, v_ctx, zv_ctx
        uk = {"use_cond": False, "use_tessera": use_tessera} if uncond is None else uncond
        outs, hs, vs = [], [], []
        for _ in range(n_future):
            r = self(batch, z, v, use_cond=use_cond, use_tessera=use_tessera, zv=zv, use_dem=use_dem, use_date=use_date,
                     use_anchor=use_anchor)
            nxt, nv, hl = r[0][:, -1], (r[2][:, -1] if zv is not None else None), r[1][:, -1]
            hs.append(hl)
            if cfg_scale != 1.0:
                ru = self(batch, z, v, zv=zv, use_dem=use_dem, use_date=use_date, use_anchor=use_anchor, **uk)
                nxt = ru[0][:, -1] + cfg_scale * (nxt - ru[0][:, -1])
                if nv is not None:
                    nv = ru[2][:, -1] + cfg_scale * (nv - ru[2][:, -1])
                hl = ru[1][:, -1] + cfg_scale * (hl - ru[1][:, -1])     # guided hidden state for sampling
            if sample and nv is not None:                                  # draw this step's EO-VAE tokens
                nv = self.flow.sample(hl.float(), flow_steps)
            outs.append(nxt)
            z = torch.cat([z, nxt[:, None]], 1)
            v = torch.cat([v, torch.ones_like(v[:, :1])], 1)             # predicted tokens are cloud-free
            if nv is not None:
                vs.append(nv)
                zv = torch.cat([zv, nv[:, None].to(zv.dtype)], 1)
        if zv_ctx is not None:
            return torch.stack(outs, 1), torch.stack(vs, 1)
        return (torch.stack(outs, 1), torch.stack(hs, 1)) if return_hidden else torch.stack(outs, 1)
