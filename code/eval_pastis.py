"""PASTIS early-season crop mapping: does the world model's forecast carry information a spatial task can use?

The model observes the first 5 steps (50 days) of a 150-day window starting --start (default 2019-03-01,
so context = March to mid-April and the forecast covers late April to July, when summer crops emerge) and
rolls out the remaining 10 steps. A frozen-feature segmentation head (trainable L-TAE over steps per token +
single-level conv upsampler, the protocol of GeoJEPA's scripts/readout_pastis.py) is fitted on each arm:
    ctx            5 observed steps                       (floor: what an encoder sees early in the season)
    ctx+fc_none    5 observed + 10 forecast, unconditioned (the world model's dynamics alone)
    ctx+fc_era5    5 observed + 10 forecast with the ERA5-only action (models trained on era5land/full)
    ctx+true       5 observed + the encoder tokens of the 10 true future steps (ceiling)
Headline: recovered = (mIoU[ctx+fc] - mIoU[ctx]) / (mIoU[ctx+true] - mIoU[ctx]), the fraction of the true
future's crop information the forecast recovers, with paired per-seed differences (every arm sees the same
labelled subsets). Folds: train 1-3, val 4 (lr and step selection per arm and label fraction), test 5.
mIoU over classes present in the test fold, void (19) excluded, background included.
Also reported: the latent forecast L1 on PASTIS vs latent persistence (domain-transfer sanity check).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.pastis import N_CLASSES, VOID, PastisWindows
from scripts.build_pastis import OUT as PASTIS_OUT
from models.world_model import N_CTX_STEPS, N_STEPS, WorldModel
from train_utils import to_device

STATS = "/nfs-stor/diaa.abuhani/eojepa/stats/stats.npz"
TRAIN_FOLDS, VAL_FOLDS, TEST_FOLDS = (1, 2, 3), (4,), (5,)


# ---------------------------------------------------------------- head (from GeoJEPA models/vit.py, geojepa.py)
def sincos_time(dim: int, t: torch.Tensor, period: float = 1000.0) -> torch.Tensor:
    half = dim // 2
    f = torch.exp(-math.log(period) * torch.arange(half, device=t.device) / half)
    a = t[..., None].float() * f
    return torch.cat([a.sin(), a.cos()], -1)


class LTAE(nn.Module):
    """Lightweight temporal attention (Garnot & Landrieu 2020): learned master query per head, values = input
    channel groups, real elapsed days as positions; masked steps (cloudy / missing) are ignored."""

    def __init__(self, dim: int, n_head: int = 8, d_k: int = 32):
        super().__init__()
        self.h, self.dk, self.dim, self.g = n_head, d_k, dim, dim // n_head
        self.q = nn.Parameter(torch.randn(n_head, d_k) * d_k ** -0.5)
        self.to_k = nn.Linear(self.g, d_k)
        self.norm_in, self.norm_out = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, x, t, mask):
        """x (B, T, D), t (T,) days, mask (B, T) bool -> (B, D)."""
        b, T, _ = x.shape
        x = self.norm_in(x) + sincos_time(self.dim, t)[None]
        xg = x.reshape(b, T, self.h, self.g)
        att = (self.to_k(xg) * self.q).sum(-1) / self.dk ** 0.5                      # (B, T, H)
        mask = mask | ~mask.any(1, keepdim=True)                                     # all masked -> use all
        att = att.masked_fill(~mask[..., None], float("-inf")).softmax(1)
        out = (att[..., None] * xg).sum(1).reshape(b, self.dim)
        return self.norm_out(out + self.mlp(out))


class Head(nn.Module):
    def __init__(self, dim: int, grid: int = 16, img: int = 128, width: int = 256):
        super().__init__()
        self.grid = grid
        self.ltae = LTAE(dim)
        self.norm, self.proj = nn.LayerNorm(dim), nn.Conv2d(dim, width, 1)
        blocks, c = [], width
        for i in range(int(round(math.log2(img / grid)))):
            nxt = max(width // 2 ** (i + 1), 32)
            blocks += [nn.ConvTranspose2d(c, nxt, 2, 2), nn.BatchNorm2d(nxt), nn.GELU()]
            c = nxt
        self.up, self.cls = nn.Sequential(*blocks), nn.Conv2d(c, N_CLASSES, 1)

    def forward(self, z, t, mask):
        """z (B, T, N, D), t (T,), mask (B, T, N) -> logits (B, C, H, W)."""
        B, T, N, D = z.shape
        h = self.ltae(z.permute(0, 2, 1, 3).reshape(B * N, T, D), t, mask.permute(0, 2, 1).reshape(B * N, T))
        h = self.norm(h.view(B, N, D)).transpose(1, 2).reshape(B, D, self.grid, self.grid)
        return self.cls(self.up(self.proj(h)))


# ---------------------------------------------------------------- features
@torch.no_grad()
def vae_tokens(vae, wvs, bstats, b):
    """Hybrid: EO-VAE tokens (B, 30, 256, 128) of the batch's frames (fine-tuned encoder, as in encode_vae_latents)."""
    from train_eovae import to_vae
    refl = (b["video"] * bstats[1] + bstats[0]).clamp(0, 1)
    B = refl.size(0)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = vae.encode_to_latent(to_vae(refl.flatten(0, 1)), wvs)
    return z.float().flatten(2).transpose(1, 2).reshape(B, 30, 256, -1)


def cache(wm: WorldModel, ds, conds, dev, bs, workers, limit=0, vae=None, feat_dim=None):
    """conds: name -> rollout keyword arguments. Hybrid models (vae = (EO-VAE, wavelengths, band stats)) roll out
    their EO-VAE tokens alongside; the probe features are the encoder tokens (last feat_dim channels if given:
    the final DOFA block of a multi-layer latent, to keep 6+ forecast arms in memory)."""
    n = min(len(ds), limit) if limit else len(ds)
    sub = torch.utils.data.Subset(ds, np.linspace(0, len(ds) - 1, n).astype(int).tolist())   # limit: all folds
    dl = DataLoader(sub, batch_size=bs, shuffle=False, num_workers=workers, pin_memory=True)
    D = feat_dim or wm.dim
    sl = slice(wm.dim - D, wm.dim)
    true = torch.empty(n, N_STEPS, 256, D, dtype=torch.float16)
    tv = torch.empty(n, N_STEPS, 256, dtype=torch.bool)
    fc = {c: torch.empty(n, N_STEPS - N_CTX_STEPS, 256, D, dtype=torch.float16) for c in conds}
    labels = torch.empty(n, 128, 128, dtype=torch.uint8)
    folds = torch.empty(n, dtype=torch.long)
    l1 = {c: [0.0, 0.0] for c in [*conds, "persist"]}
    t0, off = time.time(), 0
    for b in dl:
        i = torch.arange(off, off + len(b["idx"]))
        off += len(i)
        b = to_device(b, dev)
        if "tessera" in wm.kind and "tessera" not in b:        # land-context prefix present but switched off
            b["tessera"] = torch.zeros(len(i), 256, 128, device=dev)
            b["tessera_valid"] = torch.zeros(len(i), 256, device=dev)
        zfull, v = wm._steps(b)
        kv = {}
        if vae is not None:
            from train_stage2_ac import vae_targets
            b["vae"] = vae_tokens(*vae, b)
            kv = {"zv_ctx": vae_targets(b, wm.tvf)[0][:, :N_CTX_STEPS]}
        z = zfull[..., sl]
        true[i], tv[i], labels[i], folds[i] = z.half().cpu(), v.cpu(), b["label"].cpu(), b["fold"].cpu()
        vf = v[:, N_CTX_STEPS:, :, None].float()
        for c, ckw in conds.items():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = wm.pred.rollout(b, zfull[:, :N_CTX_STEPS], v[:, :N_CTX_STEPS], N_STEPS - N_CTX_STEPS, **ckw, **kv)
            p = (p[0] if kv else p)[..., sl]
            fc[c][i] = p.half().cpu()
            l1[c][0] += float(((p.float() - z[:, N_CTX_STEPS:]).abs() * vf).sum()); l1[c][1] += float(vf.sum()) * D
        # latent persistence: last valid context token per position
        last = z[:, N_CTX_STEPS - 1].clone()
        for k in range(N_CTX_STEPS - 2, -1, -1):
            miss = ~v[:, k + 1:N_CTX_STEPS].any(1)
            last = torch.where((miss & v[:, k])[..., None], z[:, k], last)
        l1["persist"][0] += float(((last[:, None] - z[:, N_CTX_STEPS:]).abs() * vf).sum())
        l1["persist"][1] += float(vf.sum()) * D
        if off % (bs * 50) < bs:
            print(f"  cache {off}/{n}  {(time.time() - t0) / 60:.1f} min", flush=True)
    return {"true": true, "tv": tv, "fc": fc, "labels": labels, "folds": folds,
            "latent_l1": {k: a / max(b, 1) for k, (a, b) in l1.items()},
            "valid_frac": {"ctx": float(tv[:, :N_CTX_STEPS].float().mean()),
                           "future": float(tv[:, N_CTX_STEPS:].float().mean())}}


STEP_T = torch.arange(N_STEPS, dtype=torch.float32) * 10 + 5         # step centre, days from window start


def arm_batch(F_, arm, idx, dev):
    """Tokens (b, T, 256, D), step days (T,), usable mask (b, T, 256) for an arm."""
    ctx, m = F_["true"][idx, :N_CTX_STEPS], F_["tv"][idx, :N_CTX_STEPS]
    if arm == "ctx":
        z, mk, T = ctx, m, N_CTX_STEPS
    elif arm == "ctx+true":
        z, mk, T = F_["true"][idx], F_["tv"][idx], N_STEPS
    elif arm.startswith("ctx+fc_"):
        f = F_["fc"][arm[7:]][idx]
        z, mk, T = torch.cat([ctx, f], 1), torch.cat([m, torch.ones(f.shape[:3], dtype=torch.bool)], 1), N_STEPS
    else:
        raise ValueError(arm)
    return z.to(dev, non_blocking=True).float(), STEP_T[:T].to(dev), mk.to(dev)


def confusion(head, F_, arm, idx, dev, bs=32):
    C = N_CLASSES
    conf = torch.zeros(C, C, dtype=torch.long, device=dev)
    head.eval()
    with torch.no_grad():
        for lo in range(0, len(idx), bs):
            j = idx[lo:lo + bs]
            z, t, mk = arm_batch(F_, arm, j, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = head(z, t, mk).argmax(1)
            y = F_["labels"][j].to(dev).long()
            k = y != VOID
            conf += torch.bincount(y[k] * C + pred[k], minlength=C * C).view(C, C)
    return conf.cpu()


def score(conf):
    tp = conf.diag().float()
    iou = tp / (conf.sum(0) + conf.sum(1) - conf.diag()).float().clamp(min=1)
    present = conf.sum(1) > 0
    present[VOID] = False
    return {"miou": float(iou[present].mean()), "oa": float(tp.sum() / conf.sum().clamp(min=1)),
            "iou": {int(c): round(float(iou[c]), 4) for c in range(N_CLASSES) if present[c]}}


def fit(F_, arm, train_idx, eval_idx, dev, lr, wd, steps, seed, head_batch, eval_every=0):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    head = Head(F_["true"].size(-1)).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    g = torch.Generator().manual_seed(seed + 12345)
    pool = torch.as_tensor(train_idx)
    trace = []
    for s in range(steps):
        head.train()
        j = pool[torch.randint(len(pool), (head_batch,), generator=g)]
        z, t, mk = arm_batch(F_, arm, j, dev)
        y = F_["labels"][j].to(dev).long()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(head(z, t, mk).float(), y, ignore_index=VOID)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if eval_every and (s + 1) % eval_every == 0:
            trace.append({"step": s + 1, "miou": score(confusion(head, F_, arm, eval_idx, dev))["miou"]})
    out = score(confusion(head, F_, arm, eval_idx, dev))
    out["trace"] = trace
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="stage-2-AC world-model checkpoint")
    ap.add_argument("--name", required=True)
    ap.add_argument("--start", default="2019-03-01")
    ap.add_argument("--fractions", default="0.1,1.0")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--lrs", default="3e-4,1e-3")
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--max_steps", type=int, default=3000)
    ap.add_argument("--select_every", type=int, default=250)
    ap.add_argument("--head_batch", type=int, default=16)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first n patches")
    ap.add_argument("--out", default="/nfs-stor/diaa.abuhani/eojepa/eval/pastis")
    ap.add_argument("--vae_ckpt", default="/nfs-stor/diaa.abuhani/eojepa/runs/eovae_ft/best.pt")
    a = ap.parse_args()
    dev = torch.device("cuda")

    wm = WorldModel.load(a.ckpt, dev)
    assert wm.kind in ("ac_meteo", "ac_meteo_tessera"), f"{wm.kind}: PASTIS has no E-OBS features"
    m, era = wm.cfg["model"], wm.cfg["data"].get("era5land")
    era = era if era and Path(era).name == "full" and Path(era, f"pastis_{a.start}.npy").exists() else None
    hybrid = bool(getattr(wm.pred, "vae_dim", 0))
    vae, tes = None, None
    if hybrid:                                 # full model and every input switched off (as in eval_hybrid.py)
        from train_eovae import VAE_DIR, WL, EOFluxVAE
        from train_stage2_ac import ablations
        assert era, "hybrid PASTIS evaluation needs the ERA5 drivers (scripts/build_pastis.py --era)"
        conds = {"full": {}, **ablations(wm.pred), "nocond": {"use_cond": False}}
        tes = str(Path(PASTIS_OUT, f"tessera_pastis_{int(a.start[:4]) - 1}.npz"))
        ev = EOFluxVAE.from_config(f"{VAE_DIR}/model_config.yaml", f"{VAE_DIR}/eo-vae.ckpt", device=dev)
        ev.load_state_dict(torch.load(a.vae_ckpt, map_location="cpu")["vae"]); ev.eval()
        st = np.load(STATS)
        vae = (ev, torch.tensor(WL, device=dev),
               tuple(torch.tensor(st[k], device=dev).view(1, 1, -1, 1, 1) for k in ("band_mean", "band_std")))
    else:
        conds = {"none": {"use_cond": False, "use_tessera": False}}
        if era:
            conds["era5"] = {"use_cond": True, "use_tessera": False}
    ds = PastisWindows(a.start, STATS, (m.get("meso_hist_days", 0) + 150, m.get("meso_vars", 5), 40, 40), era, tes)
    print(f"{a.name}: {wm.kind} step {wm.step}, window {a.start} + 150 days, conds {list(conds)}", flush=True)
    F_ = cache(wm, ds, conds, dev, a.batch_size, a.workers, a.limit, vae, 768 if wm.dim > 768 else None)
    del wm
    torch.cuda.empty_cache()
    print(f"latent L1 on PASTIS future steps {F_['latent_l1']}  token validity {F_['valid_frac']}", flush=True)

    folds = F_["folds"].numpy()
    tr = np.nonzero(np.isin(folds, TRAIN_FOLDS))[0]
    va = torch.as_tensor(np.nonzero(np.isin(folds, VAL_FOLDS))[0])
    te = torch.as_tensor(np.nonzero(np.isin(folds, TEST_FOLDS))[0])
    arms = ["ctx"] + [f"ctx+fc_{c}" for c in conds] + ["ctx+true"]
    fractions = [float(x) for x in a.fractions.split(",")]
    seeds = [int(x) for x in a.seeds.split(",")]
    lrs = [float(x) for x in a.lrs.split(",")]
    res, sel = [], {}
    for frac in fractions:
        n = max(1, round(frac * len(tr)))
        for arm in arms:
            sub = tr[np.random.default_rng(0).permutation(len(tr))[:n]]
            cand = []
            for lr in lrs:
                r = fit(F_, arm, sub, va, dev, lr, a.wd, a.max_steps, 0, a.head_batch, a.select_every)
                cand += [{"lr": lr, **t} for t in r["trace"]]
            best = max(cand, key=lambda c: c["miou"])
            sel[f"{arm}@{frac}"] = best
            print(f"[select {arm} f={frac}] lr={best['lr']:g} steps={best['step']} val mIoU {best['miou']*100:.2f}",
                  flush=True)
            for seed in seeds:
                sub = tr[np.random.default_rng(seed).permutation(len(tr))[:n]]
                r = fit(F_, arm, sub, te, dev, best["lr"], a.wd, best["step"], 1000 * seed + 7, a.head_batch)
                row = {"arm": arm, "fraction": frac, "n": n, "seed": seed, "miou": r["miou"], "oa": r["oa"],
                       "iou": r["iou"]}
                res.append(row)
                print(json.dumps({k: v for k, v in row.items() if k != "iou"}), flush=True)

    summ = {}
    for frac in fractions:
        rows = lambda arm: [r["miou"] for r in res if r["fraction"] == frac and r["arm"] == arm]
        s = {arm: {"miou": float(np.mean(rows(arm))), "std": float(np.std(rows(arm), ddof=1)) if len(seeds) > 1
                   else 0.0} for arm in arms}
        for c in conds:
            d = np.array(rows(f"ctx+fc_{c}")) - np.array(rows("ctx"))
            gap = s["ctx+true"]["miou"] - s["ctx"]["miou"]
            s[f"gain_fc_{c}"] = {"mean": float(d.mean()), "std": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                                 "recovered": float(d.mean() / gap) if gap > 0 else float("nan")}
            if "full" in conds and c != "full":    # input ablation: paired (same labelled subsets) vs the full model
                d = np.array(rows(f"ctx+fc_{c}")) - np.array(rows("ctx+fc_full"))
                s[f"delta_vs_full_{c}"] = {"mean": float(d.mean()), "std": float(d.std(ddof=1)) if len(d) > 1 else 0.0}
        summ[str(frac)] = s
    out = Path(a.out) / f"{a.name}_{a.start}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"name": a.name, "ckpt": a.ckpt, "start": a.start, "conds": list(conds),
                               "latent_l1": F_["latent_l1"], "valid_frac": F_["valid_frac"], "selected": sel,
                               "results": res, "summary": summ}, indent=1))
    print(json.dumps(summ, indent=1), flush=True)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
