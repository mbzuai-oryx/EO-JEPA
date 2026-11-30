"""Decoder-alignment diagnostic: is part of the hybrid's pixel error a mismatch between the tokens the world model
predicts and the tokens the (frozen) EO-VAE decoder was trained to decode?

The EO-VAE decoder was fine-tuned on the encoder's tokens of real frames. The world model's forecasts are L1-optimal
estimates of those tokens, which can sit off the encoder's token manifold (blended, low-variance), so the frozen
decoder may decode them badly even when they carry the right information. Here the decoder (only) is fine-tuned on
the world model's cached forecast tokens (scripts/cache_forecast_tokens.py) against the true future frames:
  - a large gain over the frozen decoder => representation misalignment (fixable at the read-out);
  - a small gain => the remaining error is in the forecast itself (the dynamics).
An epoch visits every training cube once with `frames_per_cube` random cloud-light future frames. Loss as in
train_eovae.py (masked L1 in EO-VAE band space + NDVI L1 on vegetated pixels). Epoch 0 validation = frozen decoder.
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from data.cubes import train_val_split
from data.earthnet2021 import BAND_ORDER, invalid_mask
from train_eovae import MEAN, OFFSET, STD, VAE_DIR, WL, EOFluxVAE, from_vae, ndvi
from train_utils import Logger, cosine_lr, save_ckpt, seed_all

TOK = Path("/nfs-stor/diaa.abuhani/eojepa/forecast_tokens")


class ForecastFrames(Dataset):
    """(tokens (k, 256, 128) of k future frames, true reflectance (k, 4, 128, 128) R,G,B,NIR, valid (k, 128, 128))."""

    def __init__(self, paths, tokens, k: int, min_valid: float = 0.3, all_frames: bool = False, seed: int = 0):
        self.paths, self.tok, self.k, self.min_valid, self.all, self.seed = paths, tokens, k, min_valid, all_frames, seed
        self.epoch = 0

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        h = np.load(self.paths[i])["highresdynamic"][..., 10:30]                      # future frames
        ok = ~invalid_mask(h)                                                           # (H, W, 20)
        if self.all:
            fr = list(range(20))
        else:
            rng = random.Random(self.seed * 1_000_003 + self.epoch * 100_003 + i)
            good = [t for t in range(20) if ok[:, :, t].mean() >= self.min_valid] or list(range(20))
            fr = [good[rng.randrange(len(good))] for _ in range(self.k)]
        tok = torch.from_numpy(np.asarray(self.tok[i], dtype=np.float32))              # (10, 256, 256)
        C = tok.size(-1) // 2
        z = torch.stack([tok[f // 2, :, (f % 2) * C:(f % 2 + 1) * C] for f in fr])   # (k, 256, 128)
        x = np.nan_to_num(h[:, :, BAND_ORDER][..., fr].astype(np.float32)).transpose(3, 2, 0, 1).clip(0, 1)
        m = ok[:, :, fr].transpose(2, 0, 1)
        return z, torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(m))


def decode(vae, wvs, z):
    """(N, 256, 128) packed tokens -> reflectance (N, 4, 128, 128)."""
    zz = z.transpose(1, 2).reshape(z.size(0), -1, 16, 16)
    return from_vae(vae.decode(zz, wvs))


def loss_fn(rec, refl, m, ndvi_w):
    dev = rec.device
    w = m[:, None].float()
    nrm = lambda x: (x * 1e4 + OFFSET - MEAN.to(dev)) / STD.to(dev)
    l_rec = ((nrm(rec) - nrm(refl)).abs() * w).sum() / (w.sum() * 4).clamp(min=1)
    veg = m & (ndvi(refl) >= 0.2)
    l_nd = (ndvi(rec.clamp(0, 1)) - ndvi(refl)).abs()[veg].mean() if veg.any() else rec.sum() * 0
    return l_rec + ndvi_w * l_nd, l_rec, l_nd


@torch.no_grad()
def validate(vae, wvs, dl, dev):
    vae.decoder.eval()
    s = {"px": 0.0, "n": 0, "nd": 0.0, "nv": 0}
    for z, x, m in dl:
        z, x, m = z.to(dev).flatten(0, 1), x.to(dev).flatten(0, 1), m.to(dev).flatten(0, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rec = decode(vae, wvs, z).float().clamp(0, 1)
        s["px"] += float((rec - x).abs().mean(1)[m].sum()); s["n"] += int(m.sum())
        veg = m & (ndvi(x) >= 0.2)
        s["nd"] += float((ndvi(rec) - ndvi(x)).abs()[veg].sum()); s["nv"] += int(veg.sum())
    vae.decoder.train()
    return {"val_refl_mae": s["px"] / max(s["n"], 1), "val_ndvi_mae": s["nd"] / max(s["nv"], 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="hybrid_frozen")
    ap.add_argument("--vae_ckpt", default="/nfs-stor/diaa.abuhani/eojepa/runs/eovae_ft/best.pt")
    ap.add_argument("--out", default="/nfs-stor/diaa.abuhani/eojepa/runs/decoder_align")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--frames_per_cube", type=int, default=4)
    ap.add_argument("--cubes_per_batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--ndvi_weight", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--budget_h", type=float, default=9.0)
    a = ap.parse_args()
    seed_all(0)
    dev = torch.device("cuda")
    run = Path(a.out); run.mkdir(parents=True, exist_ok=True)
    log = Logger(run)
    start = time.time()

    vae = EOFluxVAE.from_config(f"{VAE_DIR}/model_config.yaml", f"{VAE_DIR}/eo-vae.ckpt", device=dev)
    vae.load_state_dict(torch.load(a.vae_ckpt, map_location="cpu")["vae"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    for p in vae.decoder.parameters():
        p.requires_grad_(True)
    vae.decoder.train()
    wvs = torch.tensor(WL, device=dev)

    root = "/nfs-stor/diaa.abuhani/eojepa/data/earthnet2021"
    tr, val = train_val_split(root, 0.02)
    tok = {s: np.load(TOK / a.tag / f"{s}.npy", mmap_mode="r") for s in ("train", "val")}
    for s, p in (("train", tr), ("val", val)):
        names = np.load(TOK / a.tag / f"{s}_names.npy").tolist()
        assert names == [Path(x).stem for x in p[: len(names)]], f"{s}: cached forecast tokens out of order"
    tr, val = tr[: len(tok["train"])][: a.limit or None], val[: len(tok["val"])]
    ds_tr = ForecastFrames(tr, tok["train"], a.frames_per_cube)
    dl_val = DataLoader(ForecastFrames(val, tok["val"], 0, all_frames=True), batch_size=2, num_workers=4)

    opt = torch.optim.AdamW([p for p in vae.decoder.parameters()], lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
    steps_per_epoch = len(tr) // (a.cubes_per_batch * a.accum)
    total = steps_per_epoch * a.epochs
    v = validate(vae, wvs, dl_val, dev)
    log.log(event="start", epoch=0, frozen_decoder=True, **v, n_train=len(tr), n_val=len(val), steps=total)
    best, step = v["val_ndvi_mae"] + 2 * v["val_refl_mae"], 0
    for ep in range(1, a.epochs + 1):
        ds_tr.epoch = ep
        dl = DataLoader(ds_tr, batch_size=a.cubes_per_batch, shuffle=True, num_workers=a.workers, drop_last=True)
        opt.zero_grad(set_to_none=True)
        for it, (z, x, m) in enumerate(dl):
            z, x, m = z.to(dev).flatten(0, 1), x.to(dev).flatten(0, 1), m.to(dev).flatten(0, 1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                rec = decode(vae, wvs, z)
            loss, l_rec, l_nd = loss_fn(rec.float(), x, m, a.ndvi_weight)
            (loss / a.accum).backward()
            if (it + 1) % a.accum:
                continue
            lr = cosine_lr(step, total, 200, a.lr, a.lr * 0.05)
            for g in opt.param_groups:
                g["lr"] = lr
            torch.nn.utils.clip_grad_norm_(vae.decoder.parameters(), 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 100 == 0:
                log.log(step=step, epoch=ep, lr=lr, loss=loss.item(), l_rec=l_rec.item(), l_ndvi=float(l_nd),
                        mem_gb=torch.cuda.max_memory_allocated() / 1e9)
            if (time.time() - start) / 3600 > a.budget_h:
                break
        v = validate(vae, wvs, dl_val, dev)
        score = v["val_ndvi_mae"] + 2 * v["val_refl_mae"]
        log.log(event="epoch", epoch=ep, step=step, **v, best=min(best, score))
        save_ckpt(run / "last.pt", vae=vae.state_dict(), epoch=ep, step=step)
        if score < best:
            best = score
            save_ckpt(run / "best.pt", vae=vae.state_dict(), epoch=ep, step=step, **v)
        if (time.time() - start) / 3600 > a.budget_h:
            break
    log.log(event="end", epoch=ep, step=step, best=best)


if __name__ == "__main__":
    main()
