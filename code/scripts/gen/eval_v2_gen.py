"""B4 / B5 for the v2 forcing world model on GreenEarthNet.

--train_head   B4: NDVI read-out heads (models/ndvi_head.py) trained on *forecast member* tokens of training cubes
               (each iteration rolls out M members of a batch from the 5 context steps with fresh noise; targets =
               the cubes' true NDVI on clear pixels, official mask), plus the same head on the true future latents
               (oracle read-out = ceiling of the representation). Saved to <run>/ndvi_heads.pt.
--predict      B5: M-member rollouts on the test splits -> NDVI per member -> per cube <out>/<split>/<relpath>.npz with
               ndvi_mean (20, 128, 128) fp16 (scored by the official eval.py after scripts/gen/to_netcdf.py),
               ndvi_std (spread), oracle (head on the true latents); series (M, 6, 20) member mean NDVI over clear
               pixels of forest / shrub / grass / crop / all four / the whole cube, the same without the forcing, the oracle and the
               true series, and series_n (6, 20) clear-pixel counts (pair / drought / trough metrics).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.greenearthnet import GEN_ROOT, N_CTX_FRAMES, N_CTX_STEPS, N_STEPS, GenLatents, read_cube  # noqa: E402
from models.ndvi_head import NDVIHead  # noqa: E402
from models.predictor_v2 import ForcingPredictor  # noqa: E402
from train_stage2 import load_stage1  # noqa: E402
from train_utils import cosine_lr, set_lr, to_device  # noqa: E402
from train_v2 import prep, rep  # noqa: E402
from paths import remap  # noqa: E402

N_FUT = N_STEPS - N_CTX_STEPS
VEG = (10, 20, 30, 40)


class WithPixels(Dataset):
    """GenLatents item + the cube's true target NDVI (20, 128, 128) (NaN where invalid) and vegetation mask."""

    def __init__(self, lat: GenLatents):
        self.lat = lat

    def __len__(self):
        return len(self.lat)

    def __getitem__(self, i):
        it = self.lat[i]
        c = read_cube(str(GEN_ROOT / self.lat.meta["name"][it["idx"]]))
        fr, v = c["frames"][N_CTX_FRAMES:], c["valid"][N_CTX_FRAMES:]
        nd = (fr[:, 3] - fr[:, 0]) / (fr[:, 3] + fr[:, 0] + 1e-8)
        it["ndvi"] = torch.from_numpy(np.where(v, np.clip(nd, -1, 1), np.nan).astype(np.float32))
        it["veg"] = torch.from_numpy(np.isin(c["lc"], VEG))
        it["lc"] = torch.from_numpy(c["lc"].astype(np.int64))
        return it


def load_model(run: Path, dev):
    s = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    cfg = s["cfg"] = remap(s["cfg"])
    _, _, vcfg = load_stage1(cfg["model"]["stage1_ckpt"])
    stats = s["forcing_stats"]
    pred = ForcingPredictor(vcfg, None, forcing_dim=len(stats["mean"]), p_drop=cfg["model"]["p_drop"],
                            noise_dim=cfg["model"]["noise_dim"], grad_ckpt=False)
    pred.load_state_dict(s["pred"])
    return pred.to(dev).eval(), stats, cfg, s["step"]


@torch.no_grad()
def members(pred, b, M, tvf, gen=None, **kw):
    """(M, B, 20, 256, 128) forecast frame tokens of M members, and the true step tokens zv."""
    zv, fv, x, ok = prep(b, tvf)
    B = x.size(0)
    eps = torch.randn(M * B, N_STEPS, pred.noise_dim, device=x.device, generator=gen)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        f = pred.rollout(rep(x[:, :N_CTX_STEPS], M), rep(ok[:, :N_CTX_STEPS], M), rep(b["forcing"], M),
                         rep(b["date"], M), eps, N_FUT, **kw)
    # step tokens are (cell, frame): put the frame axis before the cells, as true_frames() does
    return f.float().view(M, B, N_FUT, 256, 2, -1).permute(0, 1, 2, 4, 3, 5).reshape(M, B, 2 * N_FUT, 256, -1), zv


def true_frames(zv):
    return zv[:, N_CTX_STEPS:].permute(0, 1, 3, 2, 4).reshape(zv.size(0), 2 * N_FUT, 256, -1)


def heads_ndvi(head, tok):
    sh = tok.shape[:-2]
    return head(tok.reshape(-1, 256, tok.size(-1))).view(*sh, 128, 128)


def train_head(a, pred, stats, cfg, dev):
    tvf = cfg["loss"]["token_valid_frac"]
    ds = WithPixels(GenLatents("train", stats, weather=cfg["data"].get("weather", "weather")))
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=True, drop_last=True, num_workers=a.workers,
                    persistent_workers=True)
    hf, ho = NDVIHead().to(dev), NDVIHead().to(dev)
    opt = torch.optim.AdamW(list(hf.parameters()) + list(ho.parameters()), lr=a.lr, weight_decay=0.01)
    step, t0, log = 0, time.time(), open(Path(a.run) / "ndvi_heads.log", "a")
    while step < a.steps:
        for b in dl:
            b = to_device(b, dev)
            f, zv = members(pred, b, a.members, tvf)
            y = b["ndvi"]
            w, y0 = torch.isfinite(y), torch.nan_to_num(y)
            pf, po = heads_ndvi(hf, f), heads_ndvi(ho, true_frames(zv))
            lf = ((pf - y0[None]).abs() * w[None]).sum() / (w.sum() * a.members).clamp(min=1)
            lo = ((po - y0).abs() * w).sum() / w.sum().clamp(min=1)
            set_lr(opt, cosine_lr(step, a.steps, 200, a.lr, a.lr * 0.01))
            opt.zero_grad(set_to_none=True)
            (lf + lo).backward()
            opt.step()
            step += 1
            if step % 50 == 0 or step == 1:
                r = {"step": step, "ndvi_l1_forecast_member": lf.item(), "ndvi_l1_oracle": lo.item(),
                     "min": round((time.time() - t0) / 60, 1)}
                print(json.dumps(r), flush=True); log.write(json.dumps(r) + "\n"); log.flush()
            if step >= a.steps:
                break
    torch.save({"forecast": hf.state_dict(), "oracle": ho.state_dict(), "steps": step}, Path(a.run) / "ndvi_heads.pt")


@torch.no_grad()
def predict(a, pred, stats, cfg, dev):
    tvf = cfg["loss"]["token_valid_frac"]
    h = torch.load(Path(a.run) / "ndvi_heads.pt", map_location="cpu")
    hf, ho = NDVIHead().to(dev).eval(), NDVIHead().to(dev).eval()
    hf.load_state_dict(h["forecast"]); ho.load_state_dict(h["oracle"])
    if a.head == "oracle":                       # read forecasts with the head trained on true latents (check / ablation)
        hf = ho
    for split in a.splits:
        ds = WithPixels(GenLatents(split, stats, weather=cfg["data"].get("weather", "weather")))
        if a.limit:
            ds.lat.idx = ds.lat.idx[: a.limit]
        dl = DataLoader(ds, batch_size=a.batch_size, num_workers=a.workers)
        gen = torch.Generator(device=dev).manual_seed(0)
        out, t0 = Path(a.out) / split, time.time()
        for k, b in enumerate(dl):
            done = [(out / ds.lat.meta["name"][i]).with_suffix(".npz").exists() for i in b["idx"].tolist()]
            if all(done):                                                   # resume after a timeout
                continue
            b = to_device(b, dev)
            f, zv = members(pred, b, a.members, tvf, gen)
            fn, _ = members(pred, b, a.members, tvf, gen, use_cond=False)
            nd, ndn, orc = heads_ndvi(hf, f), heads_ndvi(hf, fn), heads_ndvi(ho, true_frames(zv))
            # mean NDVI over clear pixels of each vegetation class (forest, shrub, grass, crop), of all four and of the cube:
            # w (B, 6, 20, H, W); series (..., B, 6, 20); n = clear pixels per class and frame (0 -> no observation)
            clear = torch.isfinite(b["ndvi"])[:, None]
            # + "cube": every clear pixel whatever the land cover (VegSim's cube-mean series protocol)
            cls = torch.stack([b["lc"] == c for c in VEG] + [b["veg"], torch.ones_like(b["veg"])], 1)[:, :, None]
            w = (clear & cls).float()
            den = w.sum((-1, -2)).clamp(min=1)
            ser = lambda x: (x.unsqueeze(-4) * w).sum((-1, -2)) / den
            s_f, s_n, s_t = ser(nd).cpu().numpy(), ser(ndn).cpu().numpy(), ser(torch.nan_to_num(b["ndvi"])).cpu().numpy()
            s_o = ser(orc).cpu().numpy()
            for j, idx in enumerate(b["idx"].tolist()):
                fpath = (out / ds.lat.meta["name"][idx]).with_suffix(".npz")
                fpath.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(fpath, ndvi_mean=nd[:, j].mean(0).cpu().half().numpy(),
                                    ndvi_std=nd[:, j].std(0).cpu().half().numpy(), oracle=orc[j].cpu().half().numpy(),
                                    series=s_f[:, j], series_noweather=s_n[:, j], series_true=s_t[j],
                                    series_oracle=s_o[j], series_n=w[j].sum((-1, -2)).cpu().numpy())
            if k % 100 == 0:
                print(f"{split} {k * a.batch_size}/{len(ds)} {(time.time() - t0) / 60:.1f} min", flush=True)
        print(f"{split} done {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="/nfs-stor/diaa.abuhani/eojepa/runs/v2_gen")
    ap.add_argument("--out", default="/nfs-stor/diaa.abuhani/eojepa/preds/v2_gen")
    ap.add_argument("--train_head", action="store_true")
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--splits", nargs="+", default=["val_chopped", "ood-t_chopped", "ood-s_chopped", "ood-st_chopped"])
    ap.add_argument("--members", type=int, default=2)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--head", default="forecast", choices=["forecast", "oracle"], help="head for the forecasts")
    a = ap.parse_args()
    dev = torch.device("cuda")
    pred, stats, cfg, step = load_model(Path(a.run), dev)
    for p in pred.parameters():
        p.requires_grad_(False)
    print(f"v2 predictor step {step}, members {a.members}", flush=True)
    if a.train_head:
        train_head(a, pred, stats, cfg, dev)
    if a.predict:
        predict(a, pred, stats, cfg, dev)


if __name__ == "__main__":
    main()
