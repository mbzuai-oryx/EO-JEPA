"""v2 forcing world model on GreenEarthNet: CRPS-trained ensemble of the block-causal predictor (models/predictor_v2.py).

Per training cube: M members (independent noise per member and step; the weather dropout is shared by the members
of a cube so the ensemble spread never mixes forcing on / off). Loss = fair CRPS on clear EO-VAE frame tokens of
  teacher forcing   steps 1..14 from true history
  rollout passes    future inputs (steps 5..13) = the same member's previous-pass predictions, predicting steps
                    6..14; loss.rollout_passes = int or curriculum [2, 3, 4] over thirds of training.
Validation (official GreenEarthNet val_chopped): 10-step autoregressive rollout of M members from the 5 context steps:
CRPS, ensemble-mean L1 and spread of the EO-VAE tokens, with and without the forcing. Model selection: val CRPS.
"""
from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.greenearthnet import WORK, GenLatents, N_CTX_STEPS, N_STEPS
from models.predictor_v2 import ForcingPredictor, fair_crps
from train_stage2 import load_stage1
from train_utils import (Logger, cosine_lr, count_params, load_config, param_groups, save_ckpt, seed_all, set_lr,
                         time_left_ok, to_device)

N_FUT = N_STEPS - N_CTX_STEPS


def prep(b, tvf):
    """EO-VAE frame tokens -> step tokens. Returns zv (B, 15, 256, 2, 128) targets, fv (B, 15, 256, 2) clear frames,
    x (B, 15, 256, 256) inputs (cloudy halves zeroed), ok (B, 15, 256) cells with a clear frame."""
    vae = b["vae"].float()
    B = vae.size(0)
    zv = vae.view(B, N_STEPS, 2, 256, -1).permute(0, 1, 3, 2, 4)
    fv = b["tok_valid"].view(B, N_STEPS, 2, 256).permute(0, 1, 3, 2) >= tvf
    return zv, fv, (zv * fv[..., None]).flatten(-2), fv.any(-1)


def rep(t, M):
    return t.repeat(M, *([1] * (t.dim() - 1)))


def rollout_passes(cfg, step, total):
    s = cfg["loss"].get("rollout_passes", 2)
    return s if isinstance(s, int) else s[min(len(s) - 1, step * len(s) // max(total, 1))]


def step_loss(pred, b, M, passes, tvf):
    zv, fv, x, ok = prep(b, tvf)
    B, dev = x.size(0), x.device
    eps = torch.randn(M * B, N_STEPS, pred.noise_dim, device=dev)
    keep = rep(pred.keep(B, dev), M)
    F_, D_ = rep(b["forcing"], M), rep(b["date"], M)
    sh = lambda p, s: p.float().view(M, B, s, 256, 2, -1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        p = pred(rep(x[:, :-1], M), rep(ok[:, :-1], M), F_, D_, eps, keep)              # predicts steps 1..14
        tf = fair_crps(sh(p, N_STEPS - 1), zv[:, 1:], fv[:, 1:].float())
        ok_r = rep(torch.cat([ok[:, :N_CTX_STEPS], torch.ones_like(ok[:, N_CTX_STEPS:-1])], 1), M)
        prev, ro = p, []
        for _ in range(passes - 1):
            xr = torch.cat([rep(x[:, :N_CTX_STEPS], M), prev[:, N_CTX_STEPS - 1:-1].to(x.dtype)], 1)
            prev = pred(xr, ok_r, F_, D_, eps, keep)
            ro.append(fair_crps(sh(prev[:, N_CTX_STEPS:], N_FUT - 1), zv[:, N_CTX_STEPS + 1:],
                                fv[:, N_CTX_STEPS + 1:].float()))
    out = {"crps_tf": tf[0], "l1_tf": tf[1], "spread_tf": tf[2]}
    if ro:
        out.update(crps_roll=torch.stack([r[0] for r in ro]).mean(), l1_roll=torch.stack([r[1] for r in ro]).mean(),
                   spread_roll=torch.stack([r[2] for r in ro]).mean())
    out["loss"] = out["crps_tf"] + out.get("crps_roll", 0.0)
    return out


@torch.no_grad()
def evaluate(pred, dl, M, tvf, dev, max_batches=0):
    pred.eval()
    agg, n = defaultdict(float), 0
    g = torch.Generator(device=dev).manual_seed(0)
    for k, b in enumerate(dl):
        if max_batches and k >= max_batches:
            break
        b = to_device(b, dev)
        zv, fv, x, ok = prep(b, tvf)
        B = x.size(0)
        eps = torch.randn(M * B, N_STEPS, pred.noise_dim, device=dev, generator=g)
        args = (rep(x[:, :N_CTX_STEPS], M), rep(ok[:, :N_CTX_STEPS], M), rep(b["forcing"], M), rep(b["date"], M), eps)
        w = fv[:, N_CTX_STEPS:].float()
        for tag, kw in (("", {}), ("_noweather", {"use_cond": False})):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = pred.rollout(*args, N_FUT, **kw)
            c, l1, sp = fair_crps(f.float().view(M, B, N_FUT, 256, 2, -1), zv[:, N_CTX_STEPS:], w)
            agg[f"val_crps{tag}"] += c.item() * B; agg[f"val_l1{tag}"] += l1.item() * B; agg[f"val_spread{tag}"] += sp.item() * B
        e = (zv[:, N_CTX_STEPS:] - zv[:, N_CTX_STEPS - 1:N_CTX_STEPS, :, 1:2]).abs().mean(-1)   # last context frame
        agg["val_l1_persist"] += ((e * w).sum() / w.sum().clamp(min=1)).item() * B
        n += B
    pred.train()
    return {k: v / max(n, 1) for k, v in agg.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v2_gen.yaml")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    seed_all(cfg["run"]["seed"])
    run = Path(cfg["run"]["dir"]); run.mkdir(parents=True, exist_ok=True)
    log, dev, start = Logger(run), torch.device("cuda"), time.time()
    m, o, d, r = cfg["model"], cfg["optim"], cfg["data"], cfg["run"]
    enc, pred_sd, vcfg = load_stage1(m["stage1_ckpt"])
    del enc
    wx = cfg["data"].get("weather", "weather")                       # gen/<wx>: weather (ERA5) | weather_era5land
    st = np.load(WORK / wx / "stats.npz")
    stats = {"mean": st["mean"], "std": st["std"]}
    pred = ForcingPredictor(vcfg, pred_sd, forcing_dim=len(stats["mean"]), p_drop=m["p_drop"],
                            noise_dim=m["noise_dim"], grad_ckpt=m["grad_ckpt"]).to(dev)
    new = {k: o["new_lr_scale"] for k in ("in_proj.", "out_proj.", "cld", "type_emb", "f_act.", "f_date.", "null", "noise.")}
    opt = torch.optim.AdamW(param_groups(pred.named_parameters(), o["wd"], new), lr=o["lr"], betas=(0.9, 0.999))
    step, best = 0, float("inf")
    ck = run / "last.pt"
    if ck.exists():
        s = torch.load(ck, map_location="cpu", weights_only=False)   # own checkpoint; holds numpy forcing stats
        pred.load_state_dict(s["pred"]); opt.load_state_dict(s["opt"]); step, best = s["step"], s.get("best", best)
        log.log(event="resume", step=step)
    else:
        log.log(event="start", pred_params=count_params(pred), cfg=cfg)
    tr = GenLatents(d["train_split"], stats, weather=wx)
    if d.get("limit"):
        tr.idx = tr.idx[: d["limit"]]
    va = GenLatents(d["val_split"], stats, weather=wx)
    dl_tr = DataLoader(tr, batch_size=o["batch_size"], shuffle=True, drop_last=True, num_workers=d["workers"],
                       pin_memory=True, persistent_workers=True)
    dl_va = DataLoader(va, batch_size=o["batch_size"], num_workers=d.get("val_workers", 4))
    log.log(event="data", n_train=len(tr), n_val=len(va))
    M, tvf, total = m["members"], cfg["loss"]["token_valid_frac"], o["total_steps"]
    stop = False
    while step < total and not stop:
        for b in dl_tr:
            b = to_device(b, dev)
            lr = cosine_lr(step, total, o["warmup"], o["lr"], o["final_lr"])
            set_lr(opt, lr)
            npass = rollout_passes(cfg, step, total)
            out = step_loss(pred, b, M, npass, tvf)
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            gn = torch.nn.utils.clip_grad_norm_(pred.parameters(), o["clip"])
            opt.step()
            step += 1
            if step % r["log_every"] == 0 or step == 1:
                log.log(step=step, **{k: v.item() for k, v in out.items()}, passes=npass, lr=lr, grad_norm=gn.item(),
                        mem_gb=torch.cuda.max_memory_allocated() / 1e9)
            last = step >= total or not time_left_ok(start, r["budget_h"])
            if step % r["val_every"] == 0 or last:
                v = evaluate(pred, dl_va, M, tvf, dev, r.get("val_batches", 0))
                is_best = v["val_crps"] < best
                best = min(best, v["val_crps"])
                log.log(step=step, best_val=best, **v)
                state = dict(pred=pred.state_dict(), opt=opt.state_dict(), step=step, best=best, cfg=cfg,
                             vjepa_cfg=vcfg.to_dict(), forcing_stats=stats)
                save_ckpt(ck, **state)
                if is_best:
                    save_ckpt(run / "best.pt", **{k: v_ for k, v_ in state.items() if k != "opt"})
            if last:
                stop = True
                break
    log.log(event="end", step=step, best_val=best, done=step >= total)


if __name__ == "__main__":
    main()
