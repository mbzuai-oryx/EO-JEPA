"""Predictors, both initialised from the pretrained V-JEPA 2 predictor (12 layers, width 384, 3D-RoPE).

JEPAPredictor (stage 1): the V-JEPA 2 predictor, unchanged: context tokens + mask tokens at the target
    positions -> predicted target features.
EOPredictor (stage 2): forecasting predictor. Input = 5 context slots of encoder tokens + learned mask
    tokens for the 10 future slots (one token per future slot). Joint, non-autoregressive prediction of
    all 2560 future tokens. Conditioning: c_clim added once at the input; c_spatial added at the input and
    re-injected before every 4th block through zero-initialised per-channel gates. Optional latent head.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from transformers import VJEPA2Config
from transformers.models.vjepa2.modeling_vjepa2 import VJEPA2Predictor

from .latent_head import FlowHead, LaplaceHead
from .weather import WeatherConditioner


# encoder-width-dependent predictor parameters: re-initialised when the encoder width changes (e.g. DOFA, 768)
_ENC_WIDTH_KEYS = ("embeddings.predictor_embeddings.", "proj.")


def _hf_predictor(cfg: VJEPA2Config, pred_sd: dict | None) -> VJEPA2Predictor:
    p = VJEPA2Predictor(cfg)
    if pred_sd is not None:
        own = p.state_dict()
        skip = [k for k, v in pred_sd.items() if k in own and own[k].shape != v.shape]
        assert all(k.startswith(_ENC_WIDTH_KEYS) for k in skip), f"unexpected shape mismatch: {skip}"
        r = p.load_state_dict({k: v for k, v in pred_sd.items() if k not in skip}, strict=False)
        assert set(r.missing_keys) == set(skip) and not r.unexpected_keys, (r.missing_keys, r.unexpected_keys)
        if skip:
            print(f"predictor: kept pretrained blocks, re-initialised {skip} for encoder width {cfg.hidden_size}")
    return p


def _run_layers(layers, x, pos, grad_ckpt, training, hook=None):
    for i, layer in enumerate(layers):
        if hook is not None:
            x = hook(i, x)
        if grad_ckpt and training:
            x = checkpoint(layer, x, pos, use_reentrant=False)[0]
        else:
            x = layer(x, pos)[0]
    return x


class JEPAPredictor(nn.Module):
    def __init__(self, cfg: VJEPA2Config, pred_sd: dict | None = None, grad_ckpt: bool = False):
        super().__init__()
        self.p = _hf_predictor(cfg, pred_sd)
        self.grad_ckpt = grad_ckpt

    def forward(self, ctx: torch.Tensor, ctx_idx: torch.Tensor, tgt_idx: torch.Tensor, mask_index: int = 0):
        B, Nt = tgt_idx.shape
        e = self.p.embeddings
        x = torch.cat([e.predictor_embeddings(ctx),
                       e.mask_tokens[mask_index % e.num_mask_tokens].expand(B, Nt, -1)], 1)
        pos = torch.cat([ctx_idx, tgt_idx], 1)
        x = _run_layers(self.p.layer, x, pos, self.grad_ckpt, self.training)
        return self.p.proj(self.p.layernorm(x[:, ctx.size(1):]))


class EOPredictor(nn.Module):
    def __init__(self, cfg: VJEPA2Config, pred_sd: dict | None = None, n_slots: int = 15, n_ctx_slots: int = 5,
                 inject_every: int = 4, p_anom_drop: float = 0.15, latent: str = "laplace", z_dim: int = 32,
                 flow_width: int = 512, flow_depth: int = 3, grad_ckpt: bool = False):
        super().__init__()
        hf = _hf_predictor(cfg, pred_sd)
        d, D = cfg.pred_hidden_size, cfg.hidden_size
        self.P = (cfg.crop_size // cfg.patch_size) ** 2
        self.n_slots, self.n_ctx_slots = n_slots, n_ctx_slots
        self.n_fut = n_slots - n_ctx_slots
        self.in_proj, self.layers, self.norm, self.out_proj = hf.embeddings.predictor_embeddings, hf.layer, hf.layernorm, hf.proj
        # one learned mask token per future slot (pretrained V-JEPA 2 has 10 mask tokens: reuse them)
        mt = hf.embeddings.mask_tokens.detach().reshape(-1, d)
        self.mask_tokens = nn.Parameter(mt[:self.n_fut].clone() if mt.size(0) >= self.n_fut else torch.zeros(self.n_fut, d))
        self.cond = WeatherConditioner(d, enc_dim=D, n_slots=n_slots, n_ctx_slots=n_ctx_slots, p_drop=p_anom_drop)
        self.inject_at = [i for i in range(inject_every, len(self.layers), inject_every)]
        self.gates = nn.Parameter(torch.zeros(len(self.inject_at), d))
        self.latent = latent
        if latent == "noise":
            self.z_proj = nn.Linear(z_dim, d)
            self.z_dim = z_dim
        elif latent == "flow":
            self.flow = FlowHead(d, D, flow_width, flow_depth)
        elif latent == "laplace":
            self.scale = LaplaceHead(d, D)
        self.grad_ckpt = grad_ckpt

    def forward(self, batch: dict, ctx: torch.Tensor, ctx_valid: torch.Tensor, use_anomaly: bool | None = None,
                z: torch.Tensor | None = None):
        """ctx (B, 5*256, D) encoder tokens of the 10 context frames.
        Returns pred (B, 10*256, D) and predictor hidden states h (B, 10*256, d) for the future tokens."""
        B, Nc, _ = ctx.shape
        c_clim, c_spatial = self.cond(batch, ctx, ctx_valid, use_anomaly)      # (B,S,d), (B,S,P,d)
        fut = self.mask_tokens[None, :, None].expand(B, -1, self.P, -1)       # (B, 10, P, d)
        if self.latent == "noise":
            z = torch.randn(B, self.z_dim, device=ctx.device) if z is None else z
            fut = fut + self.z_proj(z)[:, None, None]
        x = torch.cat([self.in_proj(ctx), fut.flatten(1, 2)], 1)               # (B, 3840, d)
        c_sp = c_spatial.flatten(1, 2)                                         # (B, 3840, d)
        x = x + c_sp + c_clim.repeat_interleave(self.P, 1)

        gate_of = {l: k for k, l in enumerate(self.inject_at)}

        def hook(i, h):
            return h + self.gates[gate_of[i]] * c_sp if i in gate_of else h

        x = _run_layers(self.layers, x, None, self.grad_ckpt, self.training, hook)
        h = self.norm(x[:, Nc:])
        return self.out_proj(h), h

    @torch.no_grad()
    def forecast(self, batch, ctx, ctx_valid, cfg_scale: float = 1.0, sample: bool = False, steps: int = 16):
        """Anomaly-CFG: pred = uncond + w * (cond - uncond); w = 1 is plain conditional prediction.
        sample=True draws from the flow / Laplace head (applied to the guided hidden state)."""
        pc, hc = self(batch, ctx, ctx_valid, use_anomaly=True)
        if cfg_scale != 1.0:
            pu, hu = self(batch, ctx, ctx_valid, use_anomaly=False)
            pc, hc = pu + cfg_scale * (pc - pu), hu + cfg_scale * (hc - hu)
        if sample and self.latent == "flow":
            return self.flow.sample(hc, steps)
        if sample and self.latent == "laplace":
            return self.scale.sample(hc, pc)
        return pc
