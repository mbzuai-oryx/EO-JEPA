"""Pixel read-out on a frozen world model (stage 2 or stage 2-AC; models/world_model.py), all frozen.

Three heads are trained side by side on the same batches (masked L1 on cloud-free future pixels, in
standardised band units):
  probe   LinearProbe  on the predicted future tokens   (how linearly decodable the forecast latent is)
  decoder TokenDecoder on the predicted future tokens   (the forecast, read out to pixels)
  oracle  TokenDecoder on the encoder's tokens of the TRUE future frames (reconstruction ceiling: what
          the latent space can represent at all, independent of forecast quality)
model.residual: true makes every head predict the CHANGE from the last cloud-free context pixel
(output = persistence + head(tokens)), so fine spatial detail comes from the observed context and the
latent only has to carry what changes. Nothing is back-propagated into the encoder or predictor.
Validation reports reflectance MAE of each head and of pixel persistence (last cloud-free context pixel) on
the 2% held-out training cubes. AC world models are rolled out 10 steps per batch, as at test time.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from models.pixel_decoder import LinearProbe, TokenDecoder
from models.world_model import N_CTX_FRAMES, WorldModel
from train_utils import (Logger, cosine_lr, count_params, load_config, make_loaders, param_groups, save_ckpt,
                         seed_all, set_lr, time_left_ok, to_device)

HEADS = ("probe", "decoder", "oracle")


def load_world_model(stage2_ckpt: str, dev):
    """Backward-compatible loader (used by scripts/eval_seasonal_pairs.py): stage-2 (enc, pred, cfg, step)."""
    wm = WorldModel.load(stage2_ckpt, dev)
    return wm.enc, wm.pred, wm.cfg, wm.step


@torch.no_grad()
def features(enc, pred, batch, token_valid_frac: float, oracle: bool = True):
    """Backward-compatible stage-2 features: predicted future tokens and the true clip's future tokens."""
    wm = WorldModel(enc, pred, {"loss": {"token_valid_frac": token_valid_frac}, "data": {}}, None, "stage2")
    return wm.forecast_and_truth(batch, truth=oracle)


def persistence(video: torch.Tensor, valid: torch.Tensor, n_ctx: int = N_CTX_FRAMES, n_fut: int = 20):
    """Last cloud-free context pixel per location; 0 (= band mean) where no context frame is valid.
    video (B, T, C, H, W) standardised; valid (B, T, H, W)."""
    v, m = video[:, :n_ctx], valid[:, :n_ctx].float()
    t = torch.arange(n_ctx, device=v.device).view(1, -1, 1, 1)
    last = torch.where(m > 0, t, torch.full_like(t, -1)).amax(1)                   # (B, H, W)
    idx = last.clamp(min=0)[:, None, None].expand(-1, 1, v.size(2), -1, -1)
    out = v.gather(1, idx).squeeze(1)                                              # (B, C, H, W)
    out = torch.where((last >= 0)[:, None], out, torch.zeros_like(out))
    return out[:, None].expand(-1, n_fut, -1, -1, -1)


def masked_l1(x, y, m):
    """x, y (B, T, C, H, W); m (B, T, H, W) bool."""
    w = m[:, :, None].float()
    return ((x - y).abs() * w).sum() / (w.sum() * x.size(2)).clamp(min=1)


def to_reflectance(x, band_mean, band_std):
    return (x * band_std + band_mean).clamp(0, 1)


def build_heads(D: int, dcfg: dict) -> torch.nn.ModuleDict:
    slots = {k: dcfg[k] for k in ("n_slots", "tubelet") if k in dcfg}      # per-frame latents: 20 slots x 1
    return torch.nn.ModuleDict({"probe": LinearProbe(D, **slots), "decoder": TokenDecoder(D, **dcfg),
                                "oracle": TokenDecoder(D, **dcfg)})


def read_out(heads, p, y, batch, residual: bool) -> dict:
    """Standardised pixel forecasts (B, 20, C, H, W) of every head, plus persistence."""
    base = persistence(batch["video"], batch["valid"])
    out = {"probe": heads["probe"](p), "decoder": heads["decoder"](p), "oracle": heads["oracle"](y)}
    if residual:
        out = {k: v + base for k, v in out.items()}
    out["persistence"] = base
    return out


def world_model_ckpt(cfg: dict) -> str:
    return cfg["model"].get("world_ckpt") or cfg["model"]["stage2_ckpt"]


@torch.no_grad()
def evaluate(wm, heads, dl, cfg, dev, bstats):
    for h in heads.values():
        h.eval()
    tot = {f"val_mae_{k}": 0.0 for k in (*HEADS, "persist")}
    n = 0
    for i, b in enumerate(dl):
        if cfg["run"].get("val_batches") and i >= cfg["run"]["val_batches"]:
            break
        b = to_device(b, dev)
        p, y = wm.forecast_and_truth(b)
        tgt = to_reflectance(b["video"][:, N_CTX_FRAMES:], *bstats)
        m = b["valid"][:, N_CTX_FRAMES:]
        outs = read_out(heads, p, y, b, cfg["model"].get("residual", False))
        outs["persist"] = outs.pop("persistence")
        B = p.size(0)
        for k, o in outs.items():
            tot[f"val_mae_{k}"] += masked_l1(to_reflectance(o, *bstats), tgt, m).item() * B
        n += B
    for h in heads.values():
        h.train()
    return {k: v / max(n, 1) for k, v in tot.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/decoder.yaml")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    seed_all(cfg["run"]["seed"])
    run = Path(cfg["run"]["dir"]); run.mkdir(parents=True, exist_ok=True)
    log = Logger(run)
    dev = torch.device("cuda")
    start = time.time()

    wm = WorldModel.load(world_model_ckpt(cfg), dev)
    cfg["data"].update(wm.data_flags())                     # raw meteorology / ERA5-Land if the model uses them
    residual = cfg["model"].get("residual", False)
    heads = build_heads(wm.dim, cfg["model"]["decoder"]).to(dev)
    st = np.load(cfg["data"]["stats"])
    bstats = tuple(torch.tensor(st[k], device=dev).view(1, 1, -1, 1, 1) for k in ("band_mean", "band_std"))

    o = cfg["optim"]
    opt = torch.optim.AdamW(param_groups(heads.named_parameters(), o["wd"]), lr=o["lr"], betas=(0.9, 0.999))
    step, best = 0, float("inf")
    ck = run / "last.pt"
    if ck.exists():
        s = torch.load(ck, map_location="cpu")
        heads.load_state_dict(s["heads"]); opt.load_state_dict(s["opt"]); step = s["step"]; best = s["best"]
        log.log(event="resume", step=step)
    else:
        log.log(event="start", world_model=wm.kind, world_step=wm.step,
                **{f"params_{k}": count_params(h) for k, h in heads.items()}, cfg=cfg)

    dl_tr, dl_val = make_loaders(cfg)
    log.log(event="data", n_train=len(dl_tr.dataset), n_val=len(dl_val.dataset))
    r, total = cfg["run"], o["total_steps"]
    stop = False
    while step < total and not stop:
        for b in dl_tr:
            b = to_device(b, dev)
            lr = cosine_lr(step, total, o["warmup"], o["lr"], o["final_lr"])
            set_lr(opt, lr)
            p, y = wm.forecast_and_truth(b)
            tgt, m = b["video"][:, N_CTX_FRAMES:], b["valid"][:, N_CTX_FRAMES:]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outs = read_out(heads, p, y, b, residual)
            outs.pop("persistence")
            losses = {k: masked_l1(v.float(), tgt, m) for k, v in outs.items()}
            opt.zero_grad(set_to_none=True)
            sum(losses.values()).backward()
            gn = torch.nn.utils.clip_grad_norm_(heads.parameters(), o["clip"])
            opt.step()
            step += 1
            if step % r["log_every"] == 0 or step == 1:
                log.log(step=step, lr=lr, grad_norm=gn.item(), **{f"l1_{k}": v.item() for k, v in losses.items()},
                        mem_gb=torch.cuda.max_memory_allocated() / 1e9)
            last = step >= total or not time_left_ok(start, r["budget_h"])
            if step % r["val_every"] == 0 or last:
                v = evaluate(wm, heads, dl_val, cfg, dev, bstats)
                is_best = v["val_mae_decoder"] < best
                best = min(best, v["val_mae_decoder"])
                log.log(step=step, best_val=best, **v)
                state = dict(heads=heads.state_dict(), opt=opt.state_dict(), step=step, best=best, cfg=cfg)
                save_ckpt(ck, **state)
                if is_best:
                    save_ckpt(run / "best.pt", **{k: v_ for k, v_ in state.items() if k != "opt"})
            if last:
                stop = True
                break
    log.log(event="end", step=step, best_val=best, done=step >= total)


if __name__ == "__main__":
    main()
