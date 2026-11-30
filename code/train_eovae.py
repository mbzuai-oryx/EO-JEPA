"""Fine-tune EO-VAE (models: github.com/nilsleh/eo-vae, weights nilsleh/eo-vae) on EarthNet2021 frames, so that its
latent can serve as a decodable forecast target for our 4 bands.

Why: off the shelf, EO-VAE reconstructs EN21 R,G,B,NIR with low reflectance error (~0.012) but distorts the red/NIR
ratio (red over-, NIR under-estimated; NDVI MAE 0.07, bias -0.056 on clear vegetated pixels; logs/vaediag-289389).
Input set-up = the best of scripts/vae_band_diag.py: NIR given the B8A wavelength (0.865 um), DN = reflectance x 1e4
+ 1000, EO-VAE's S2L2A z-score, 128 -> 256 px bilinear (the 10 m training GSD); outputs area-downsampled back.

Samples: one random mostly-clear frame (>= 70% valid pixels) of a random training cube, random flips / 90 deg
rotations. Loss, on valid pixels only:
  L1 in EO-VAE's normalised band space + ndvi_weight * L1 on NDVI of vegetated pixels (true NDVI >= 0.2)
  + kl_weight * KL(posterior || N(0, I))
Latent noise as in EO-VAE training (with prob latent_noise_p the normalised latent gets Gaussian noise with
sigma ~ U(0, noise_tau)) keeps the decoder tolerant of imperfect, predicted latents. The latent BatchNorm statistics
stay frozen, so encode_to_latent / decode keep their meaning. Encoder at lr x enc_lr_scale, decoder at lr.
Validation (held-out training cubes, clear frames): per-band bias / MAE and NDVI MAE / bias, the numbers to beat
being those of the released weights. Best checkpoint by NDVI MAE + 2 x mean reflectance MAE.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/nfs-stor/diaa.abuhani/eojepa/pylib_eovae")
sys.path.insert(0, "/nfs-stor/diaa.abuhani/eojepa/eo-vae")
from einops import rearrange  # noqa: E402
from eo_vae.models.new_autoencoder import EOFluxVAE  # noqa: E402

from data.cubes import train_val_split  # noqa: E402
from data.earthnet2021 import BAND_ORDER, invalid_mask  # noqa: E402
from train_utils import Logger, cosine_lr, load_config, save_ckpt, seed_all, time_left_ok  # noqa: E402

VAE_DIR = "/nfs-stor/diaa.abuhani/eojepa/weights/eo-vae"
WL = [0.665, 0.56, 0.49, 0.865]
# EO-VAE S2L2A custom stats of B04, B03, B02 and, for NIR, B08's (with the B8A wavelength): the pairing that scored
# best in scripts/vae_band_diag.py (B8A's own stats give a twice larger NDVI bias before fine-tuning, -0.11)
MEAN = torch.tensor([2175.4543, 2043.5834, 1825.5669, 3417.3660]).view(1, 4, 1, 1)
STD = torch.tensor([2125.3351, 2044.6618, 2140.1035, 1839.0210]).view(1, 4, 1, 1)
OFFSET = 1000.0


class Frames(Dataset):
    def __init__(self, paths, n: int, min_valid: float = 0.7, seed: int = 0, augment: bool = True):
        self.paths, self.n, self.min_valid, self.augment = paths, n, min_valid, augment
        self.rng = random.Random(seed)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = random.Random(self.rng.random() + i) if self.augment else random.Random(i)
        for _ in range(20):
            h = np.load(self.paths[rng.randrange(len(self.paths))])["highresdynamic"]
            ok = ~invalid_mask(h)
            good = np.nonzero(ok.mean((0, 1)) >= self.min_valid)[0]
            if len(good):
                t = int(good[rng.randrange(len(good))])
                x = np.nan_to_num(h[:, :, BAND_ORDER, t].astype(np.float32)).transpose(2, 0, 1).clip(0, 1)
                m = ok[:, :, t].copy()
                if self.augment:
                    k = rng.randrange(4)
                    x, m = np.rot90(x, k, (1, 2)), np.rot90(m, k)
                    if rng.random() < 0.5:
                        x, m = x[:, :, ::-1], m[:, ::-1]
                return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(m))
        return torch.zeros(4, 128, 128), torch.zeros(128, 128, dtype=torch.bool)


def to_vae(refl):
    x = ((refl * 1e4 + OFFSET).clamp(0, 1e4) - MEAN.to(refl.device)) / STD.to(refl.device)
    return F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)


def from_vae(y):
    y = F.interpolate(y.float(), size=(128, 128), mode="area")
    return (y * STD.to(y.device) + MEAN.to(y.device) - OFFSET) / 1e4


def ndvi(x):
    return (x[:, 3] - x[:, 0]) / (x[:, 3] + x[:, 0]).clamp(min=1e-3)


def forward(vae, refl, wvs, train: bool, noise_p: float = 0.0, noise_tau: float = 0.0):
    """refl (B, 4, 128, 128) -> reconstruction in normalised band space at 128 px, reflectance, posterior."""
    post = vae.encode(to_vae(refl), wvs)
    z = post.sample() if train else post.mode()
    z = rearrange(z, "... c (i pi) (j pj) -> ... (c pi pj) i j", pi=vae.ps[0], pj=vae.ps[1])
    z = vae.bn(z)                                                   # eval mode: frozen running statistics
    if train and noise_p > 0 and random.random() < noise_p:
        z = z + noise_tau * torch.rand(z.size(0), 1, 1, 1, device=z.device) * torch.randn_like(z)
    y = vae.decode(z, wvs)
    rec = from_vae(y)
    return rec, post


@torch.no_grad()
def evaluate(vae, dl, wvs, dev):
    vae.eval()
    d_sum, d_abs, n_px = torch.zeros(4), torch.zeros(4), 0
    nd_abs, nd_sum, n_veg = 0.0, 0.0, 0
    for refl, m in dl:
        refl, m = refl.to(dev), m.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rec, _ = forward(vae, refl, wvs, train=False)
        rec = rec.clamp(0, 1)
        d = (rec - refl)
        for c in range(4):
            d_sum[c] += float(d[:, c][m].sum()); d_abs[c] += float(d[:, c][m].abs().sum())
        n_px += int(m.sum())
        veg = m & (ndvi(refl) >= 0.3)
        e = (ndvi(rec) - ndvi(refl))[veg]
        nd_abs += float(e.abs().sum()); nd_sum += float(e.sum()); n_veg += int(veg.sum())
    vae.bn.eval()
    out = {f"val_bias_{b}": float(d_sum[c] / max(n_px, 1)) for c, b in enumerate("RGBN")}
    out.update({f"val_mae_{b}": float(d_abs[c] / max(n_px, 1)) for c, b in enumerate("RGBN")})
    out["val_mae"] = float(d_abs.sum() / max(n_px, 1) / 4)
    out["val_ndvi_mae"] = nd_abs / max(n_veg, 1)
    out["val_ndvi_bias"] = nd_sum / max(n_veg, 1)
    out["val_score"] = out["val_ndvi_mae"] + 2 * out["val_mae"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eovae_ft.yaml")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    seed_all(cfg["run"]["seed"])
    run = Path(cfg["run"]["dir"]); run.mkdir(parents=True, exist_ok=True)
    log = Logger(run)
    dev = torch.device("cuda")
    start = time.time()

    vae = EOFluxVAE.from_config(f"{VAE_DIR}/model_config.yaml", f"{VAE_DIR}/eo-vae.ckpt", device=dev)
    vae.train()
    vae.bn.eval()
    for p in vae.bn.parameters():
        p.requires_grad_(False)
    wvs = torch.tensor(WL, device=dev)
    o, L = cfg["optim"], cfg["loss"]
    groups = [{"params": [p for p in vae.encoder.parameters() if p.requires_grad], "lr_scale": o["enc_lr_scale"]},
              {"params": [p for p in vae.decoder.parameters() if p.requires_grad], "lr_scale": 1.0}]
    opt = torch.optim.AdamW(groups, lr=o["lr"], weight_decay=o["wd"], betas=(0.9, 0.99))
    step, best = 0, float("inf")
    ck = run / "last.pt"
    if ck.exists():
        s = torch.load(ck, map_location="cpu")
        vae.load_state_dict(s["vae"]); opt.load_state_dict(s["opt"]); step, best = s["step"], s["best"]
        log.log(event="resume", step=step)

    d = cfg["data"]
    tr, val = train_val_split(d["root"], d.get("val_frac", 0.02))
    dl_tr = DataLoader(Frames(tr, o["total_steps"] * o["batch_size"] * o.get("accum", 1), seed=step), batch_size=o["batch_size"],
                       num_workers=d["workers"], pin_memory=True, drop_last=True)
    dl_val = DataLoader(Frames(val, d["n_val"], min_valid=0.8, augment=False), batch_size=16, num_workers=4)
    if step == 0:
        v = evaluate(vae, dl_val, wvs, dev)
        log.log(event="start", step=0, **v, cfg=cfg, n_train_cubes=len(tr), n_val_cubes=len(val))
        vae.train(); vae.bn.eval()
    r = cfg["run"]
    accum, micro = o.get("accum", 1), 0                     # micro-batches per optimiser step
    opt.zero_grad(set_to_none=True)
    for refl, m in dl_tr:
        if step >= o["total_steps"]:
            break
        refl, m = refl.to(dev, non_blocking=True), m.to(dev, non_blocking=True)
        lr = cosine_lr(step, o["total_steps"], o["warmup"], o["lr"], o["final_lr"])
        for g in opt.param_groups:
            g["lr"] = lr * g["lr_scale"]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rec, post = forward(vae, refl, wvs, True, L["latent_noise_p"], L["noise_tau"])
        rec = rec.float()
        w = m[:, None].float()
        tgt = (refl * 1e4 + OFFSET - MEAN.to(dev)) / STD.to(dev)
        rec_n = (rec * 1e4 + OFFSET - MEAN.to(dev)) / STD.to(dev)
        l_rec = ((rec_n - tgt).abs() * w).sum() / (w.sum() * 4).clamp(min=1)
        veg = m & (ndvi(refl) >= 0.2)
        l_ndvi = (ndvi(rec.clamp(0, 1)) - ndvi(refl)).abs()[veg].mean() if veg.any() else rec.sum() * 0
        l_kl = post.kl().mean() / (rec.size(-1) * rec.size(-2))
        loss = l_rec + L["ndvi_weight"] * l_ndvi + L["kl_weight"] * l_kl
        (loss / accum).backward()
        micro += 1
        if micro % accum:
            continue
        gn = torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], o["clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % r["log_every"] == 0 or step == 1:
            log.log(step=step, lr=lr, loss=loss.item(), l_rec=l_rec.item(), l_ndvi=float(l_ndvi), l_kl=l_kl.item(),
                    grad_norm=gn.item(), mem_gb=torch.cuda.max_memory_allocated() / 1e9)
        last = step >= o["total_steps"] or not time_left_ok(start, r["budget_h"])
        if step % r["val_every"] == 0 or last:
            v = evaluate(vae, dl_val, wvs, dev)
            vae.train(); vae.bn.eval()
            is_best = v["val_score"] < best
            best = min(best, v["val_score"])
            log.log(step=step, best=best, **v)
            save_ckpt(ck, vae=vae.state_dict(), opt=opt.state_dict(), step=step, best=best, cfg=cfg)
            if is_best:
                save_ckpt(run / "best.pt", vae=vae.state_dict(), step=step, best=best, cfg=cfg, wavelengths=WL,
                          offset=OFFSET)
        if last:
            break
    log.log(event="end", step=step, best=best, done=step >= o["total_steps"])


if __name__ == "__main__":
    main()
