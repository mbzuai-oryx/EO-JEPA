"""One interface over the frozen world models, for read-out training and evaluation.

WorldModel.load(ckpt) accepts a stage-2 checkpoint (joint predictor, models/predictor.py) or a stage-2-AC
checkpoint (block-causal predictor, models/predictor_ac.py; detected by cfg.model.cond). Both give
    forecast(batch) -> (B, 2560, D) predicted future tokens (10 steps x 256), deterministic, conditional
    truth(batch)    -> (B, 2560, D) encoder tokens of the true future frames, in that model's target space
AC models roll out 10 steps autoregressively from the 5 context steps and encode each 2-frame step on its
own, so their token space differs from stage 2's (per-step vs whole-clip encoding): read-out heads are
model-specific. data_flags() returns what the dataset must provide (raw meteorology field, ERA5-Land).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .latent import encode_latent
from .masking import token_valid
from .predictor import EOPredictor
from .predictor_ac import ACPredictor
from paths import remap

N_CTX_FRAMES, N_CTX_STEPS, N_STEPS = 10, 5, 15


class WorldModel:
    def __init__(self, enc, pred, cfg, step, kind):
        self.enc, self.pred, self.cfg, self.step, self.kind = enc, pred, cfg, step, kind
        self.tvf = cfg["loss"]["token_valid_frac"]

    @classmethod
    def load(cls, ckpt: str, dev):
        from train_stage2 import load_stage1
        s = torch.load(remap(ckpt), map_location="cpu")
        s["cfg"] = remap(s["cfg"])
        m = s["cfg"]["model"]
        if m.get("encoder", "vjepa") == "dofa":
            from transformers import VJEPA2Config
            from .encoder_dofa import DOFA_CKPT, DOFAEncoder
            enc = DOFAEncoder(m.get("dofa_ckpt", DOFA_CKPT), layers=m.get("layers"))
            if m.get("kind") == "encoder":     # latent diagnostic: encoder only, the "forecast" is the true future
                enc.to(dev).eval()
                return cls(enc, None, s["cfg"], 0, "encoder")
            vcfg = VJEPA2Config.from_dict(s["vjepa_cfg"])
            vcfg._attn_implementation = "sdpa"
            if "enc_ema" in s:                 # fine-tuned DOFA: the EMA target encoder is the inference encoder
                enc.load_state_dict(s["enc_ema"])
        else:
            enc, _, vcfg = load_stage1(m["stage1_ckpt"])
        if "cond" in m:
            pred = ACPredictor(vcfg, None, cond=m["cond"], n_steps=N_STEPS, p_drop=m["p_drop"], latent=m["latent"],
                               meso_vars=m.get("meso_vars", 5), meso_hist_days=m.get("meso_hist_days", 0),
                               vae_dim=m.get("vae_dim", 0), use_location=m.get("use_location", True),
                               p_drop_static=m.get("p_drop_static", 0.0), vae_flow=m.get("vae_flow", False),
                               anchor=m.get("anchor", ""), p_drop_anchor=m.get("p_drop_anchor", 0.15))
            kind = f"ac_{m['cond']}"
        else:
            pred = EOPredictor(vcfg, None, n_slots=N_STEPS, n_ctx_slots=N_CTX_STEPS, inject_every=m["inject_every"],
                               p_anom_drop=m["p_anom_drop"], latent=m["latent"], z_dim=m.get("z_dim", 32),
                               flow_width=m.get("flow_width", 512), flow_depth=m.get("flow_depth", 3))
            kind = "stage2"
        pred.load_state_dict(s["pred"])
        for net in (enc, pred):
            net.to(dev).eval()
            for p in net.parameters():
                p.requires_grad_(False)
        return cls(enc, pred, s["cfg"], s["step"], kind)

    @property
    def dim(self):
        return self.enc.dim

    def data_flags(self) -> dict:
        d = self.cfg["data"]
        return {"meso": bool(d.get("meso", False)), "era5land": d.get("era5land"), "tessera": d.get("tessera")}

    def tessera_path(self, split: str) -> str | None:
        """Previous-year Tessera file for a test split or benchmark ('seasonal_windows', 'extreme_windows')."""
        t = self.cfg["data"].get("tessera")
        return t.replace("tessera_train_", f"tessera_{split}_") if t else None

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _steps(self, batch):
        """AC: per-step layer-normed encoding (B, 15, 256, D) and token validity (B, 15, 256)."""
        return encode_latent(self.enc, batch, self.tvf, self.cfg["model"].get("frame_agg", "mean"))

    @torch.no_grad()
    def _enc_steps(self, batch):
        """Encoder-only latent variants (cfg.model): tubelet 1 = one step per frame (B, 30, 256, D); tubelet 2 =
        frame pairs, averaged ("mean") or weighted per token by each frame's cloud-free fraction ("cloud").
        Returns layer-normed tokens and token validity."""
        m, v = self.cfg["model"], batch["video"]
        B, T = v.shape[:2]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tok = self.enc.encode_frames(v.flatten(0, 1)).float().view(B, T, -1, self.enc.dim)
        if m.get("tubelet", 2) == 1:
            z, tv = tok, token_valid(batch["valid"], tubelet=1, min_frac=self.tvf).view(B, T, -1)
        else:
            if m.get("frame_agg", "mean") == "cloud":
                w = F.avg_pool2d(batch["valid"].float().flatten(0, 1)[:, None], 8).view(B, T // 2, 2, -1, 1)
                w = torch.where(w.sum(2, keepdim=True) > 0, w, torch.ones_like(w))
                z = (tok.view(B, T // 2, 2, -1, self.enc.dim) * w).sum(2) / w.sum(2)
            else:
                z = tok.view(B, T // 2, 2, -1, self.enc.dim).mean(2)
            tv = token_valid(batch["valid"], min_frac=self.tvf).view(B, T // 2, -1)
        return F.layer_norm(z, (self.enc.dim,)), tv

    @torch.no_grad()
    def forecast_and_truth(self, batch, truth: bool = True):
        if self.kind == "encoder":
            fut = {k: batch[k][:, N_CTX_FRAMES:] for k in ("video", "valid")}      # only the future is read out
            z, _ = self._enc_steps(fut)
            y = z.reshape(z.size(0), -1, z.size(-1))
            return y, y
        if self.kind == "stage2":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                video = batch["video"]
                ctx = self.enc(video[:, :N_CTX_FRAMES])
                tv = token_valid(batch["valid"], min_frac=self.tvf)
                p = self.pred.forecast(batch, ctx, tv[:, :ctx.size(1)])
                y = F.layer_norm(self.enc(video), (self.enc.dim,))[:, ctx.size(1):] if truth else None
            return p.float(), (y.float() if y is not None else None)
        z, tv = self._steps(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = self.pred.rollout(batch, z[:, :N_CTX_STEPS], tv[:, :N_CTX_STEPS], N_STEPS - N_CTX_STEPS)
        B = z.size(0)
        y = z[:, N_CTX_STEPS:].reshape(B, -1, z.size(-1)) if truth else None
        return p.float().reshape(B, -1, z.size(-1)), y

    @torch.no_grad()
    def forecast_with_scale(self, batch):
        """Forecast (B, 2560, D), Laplace log-scale log b (B, 2560, D) of that forecast, true future tokens
        (B, 2560, D) and their validity (B, 2560) bool. The scale is read from the same hidden states that
        produced the forecast (AC: the rolled-out steps)."""
        if self.kind == "stage2":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                video = batch["video"]
                ctx = self.enc(video[:, :N_CTX_FRAMES])
                tv = token_valid(batch["valid"], min_frac=self.tvf)
                p, h = self.pred(batch, ctx, tv[:, :ctx.size(1)])
                lb = self.pred.scale.log_b(h)
                y = F.layer_norm(self.enc(video), (self.enc.dim,))[:, ctx.size(1):]
            return p.float(), lb.float(), y.float(), tv[:, ctx.size(1):]
        z, tv = self._steps(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p, h = self.pred.rollout(batch, z[:, :N_CTX_STEPS], tv[:, :N_CTX_STEPS], N_STEPS - N_CTX_STEPS,
                                     return_hidden=True)
            lb = self.pred.scale.log_b(h)
        B, D = z.size(0), z.size(-1)
        return (p.float().reshape(B, -1, D), lb.float().reshape(B, -1, D),
                z[:, N_CTX_STEPS:].reshape(B, -1, D), tv[:, N_CTX_STEPS:].reshape(B, -1))
