"""UniTS-style image metrics on GreenEarthNet (user, 2026-10-21): PSNR, SSIM, RMSE, MAE on RGBN reflectance and on NDVI,
plus SAM on RGBN, for the 20 target frames, as reported by UniTS (arXiv 2512.04461, Table X). UniTS does not fully
specify masking and averaging, so every model here (ours and the released baselines) is scored with one stated
protocol and the UniTS paper numbers are cited separately:
  - targets: GreenEarthNet target frames (read_cube: B04, B03, B02, B8A reflectance), official clear-pixel mask
    (dlmask < 1, SCL in {1,2,4,5,6,7}); predictions clipped to [0, 1] (RGBN) / [-1, 1] (NDVI)
  - per frame with >= 1 % clear pixels: MSE / MAE over clear pixels (and bands); PSNR = 10 log10(range^2 / MSE),
    range 1 (RGBN) / 2 (NDVI); SSIM = Gaussian-window SSIM (11 x 11, sigma 1.5, K1 0.01, K2 0.03) per band,
    averaged over clear pixels; SAM = mean spectral angle (degrees) over clear pixels
  - mean over frames, then over cubes; RMSE = sqrt of the cube-frame mean MSE
Sources: --npz_dir (ours: eval_gv1.py, keys rgbn / ndvi_mean) or --nc_dir (baselines: NetCDF ndvi_pred, NDVI only).
Output: results/experiments/units/<name>.json
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.greenearthnet import GEN_ROOT, N_CTX_FRAMES, read_cube  # noqa: E402

TRACKS = ["val_chopped", "ood-t_chopped", "ood-s_chopped", "ood-st_chopped"]
_g = torch.exp(-((torch.arange(11) - 5.0) ** 2) / (2 * 1.5 ** 2))
WIN = (_g[:, None] * _g[None]) / (_g.sum() ** 2)
A: dict = {}


def ssim_map(x, y, rng):
    """x, y (C, H, W) -> (C, H, W) SSIM map (valid region padded by reflection)."""
    c1, c2 = (0.01 * rng) ** 2, (0.03 * rng) ** 2
    w = WIN[None, None].expand(x.size(0), 1, 11, 11)
    f = lambda z: F.conv2d(F.pad(z[None], (5, 5, 5, 5), mode="reflect"), w, groups=z.size(0))[0]
    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
    return ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))


def frame_metrics(p, t, m, rng, sam=False):
    """p, t (C, H, W) float, m (H, W) bool clear."""
    mm = m[None].expand_as(t)
    d = (p - t)[mm]
    mse, mae = float((d ** 2).mean()), float(d.abs().mean())
    out = {"mse": mse, "mae": mae, "psnr": 10 * np.log10(rng ** 2 / max(mse, 1e-12)),
           "ssim": float(ssim_map(p, t, rng)[mm].mean())}
    if sam:
        pv, tv = p[:, m], t[:, m]
        cos = (pv * tv).sum(0) / (pv.norm(dim=0) * tv.norm(dim=0) + 1e-8)
        out["sam"] = float(torch.rad2deg(torch.acos(cos.clamp(-1, 1))).mean())
    return out


def pred_of(track, rel):
    if A["npz"]:
        z = np.load((Path(A["npz"]) / track / track / rel).with_suffix(".npz"))      # eval_gv1 layout
        return (z["rgbn"].astype(np.float32) if "rgbn" in z.files else None), z["ndvi_mean"].astype(np.float32)
    import h5py
    with h5py.File(Path(A["nc"]) / track / rel) as h:
        return None, np.asarray(h["ndvi_pred"][()], np.float32)


def cube(args):
    track, rel = args
    torch.set_num_threads(1)
    c = read_cube(str(GEN_ROOT / track / rel))
    tgt = torch.from_numpy(np.nan_to_num(c["frames"][N_CTX_FRAMES:].astype(np.float32)))      # (20, 4, H, W) R,G,B,N
    val = torch.from_numpy(c["valid"][N_CTX_FRAMES:])
    nd_t = ((tgt[:, 3] - tgt[:, 0]) / (tgt[:, 3] + tgt[:, 0] + 1e-8)).clamp(-1, 1)
    rgbn, ndvi = pred_of(track, rel)
    nd_p = torch.from_numpy(np.nan_to_num(ndvi, nan=0.5)).clamp(-1, 1)
    acc = {"rgbn": [], "ndvi": []}
    for f in range(tgt.size(0)):
        m = val[f]
        if m.float().mean() < 0.01:
            continue
        acc["ndvi"].append(frame_metrics(nd_p[f][None], nd_t[f][None], m, 2.0))
        if rgbn is not None:
            acc["rgbn"].append(frame_metrics(torch.from_numpy(rgbn[f]).clamp(0, 1), tgt[f].clamp(0, 1), m, 1.0, sam=True))
    return {k: {m: float(np.mean([r[m] for r in v])) for m in v[0]} for k, v in acc.items() if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--npz_dir", default="")
    ap.add_argument("--nc_dir", default="")
    ap.add_argument("--tracks", nargs="+", default=TRACKS)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="test: first n cubes per track")
    a = ap.parse_args()
    A.update(npz=a.npz_dir, nc=a.nc_dir)
    res = {}
    for track in a.tracks:
        rels = sorted(str(p.relative_to(GEN_ROOT / track)) for p in (GEN_ROOT / track).rglob("*.nc"))[: a.limit or None]
        with ProcessPoolExecutor(a.workers) as ex:
            per = [r for r in ex.map(cube, [(track, r) for r in rels], chunksize=16) if r]
        out = {}
        for k in ("rgbn", "ndvi"):
            rows = [r[k] for r in per if k in r]
            if rows:
                keys = rows[0].keys()
                agg = {m: float(np.mean([r[m] for r in rows])) for m in keys}
                agg["rmse"] = float(np.sqrt(agg.pop("mse")))
                agg["cubes"] = len(rows)
                out[k] = agg
        res[track] = out
        print(a.name, track, json.dumps({k: {m: round(v, 4) for m, v in d.items()} for k, d in out.items()}), flush=True)
    o = Path(__file__).resolve().parents[3] / "results/experiments/units"
    o.mkdir(parents=True, exist_ok=True)
    (o / f"{a.name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
