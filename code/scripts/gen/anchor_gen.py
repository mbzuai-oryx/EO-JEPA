"""Per-pixel level anchoring of GreenEarthNet NDVI forecasts, fitted on the validation split only.

    pred' = pred + alpha * (NDVI_obs - pred[t0])

NDVI_obs is the mean of the last K cloud-free context observations of the pixel (official cloud mask), pred[t0] the
first forecast step. The shift is constant per pixel, so the official R^2 (squared per-pixel temporal correlation) is
unchanged; it targets the per-pixel level bias (B08 -> B8A shift between EarthNet2021 and GreenEarthNet).
alpha has a closed form for each K (least squares over cloud-free vegetation target pixels of val_chopped):
    alpha_K = sum(e * d) / sum(d * d),   e = target - pred,  d = NDVI_obs - pred[t0]
(K, alpha) are chosen on val_chopped and then applied unchanged to the test splits.

  anchor_gen.py fit   --pred <pred_root>                     -> <pred_root>_anchor.json
  anchor_gen.py write --pred <pred_root> --out <out_root>    (uses the fitted json; val + test splits)
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import xarray as xr

GEN = Path("/nfs-stor/diaa.abuhani/eojepa/data/greenearthnet")
KS = (1, 3, 5)
VEG = (10, 20, 30, 40)
SPLITS = ["val_chopped", "ood-t_chopped", "ood-s_chopped", "ood-st_chopped"]


def load(tf, pf):
    targ, pred = xr.open_dataset(tf), xr.open_dataset(pf)
    nir, red = targ.s2_B8A, targ.s2_B04
    ok = (targ.s2_dlmask < 1) & targ.s2_SCL.isin([1, 2, 4, 5, 6, 7])
    ndvi = ((nir - red) / (nir + red + 1e-8)).where(ok).clip(-1, 1)
    t0 = pred.time.values[0]
    ctx = ndvi.sel(time=ndvi.time < t0).transpose("time", ...)
    tgt = ndvi.sel(time=pred.time).transpose("time", ...)
    p = pred.ndvi_pred.transpose("time", *tgt.dims[1:]).clip(-1, 1)
    return targ, pred, ctx, tgt, p


def last_k(ctx, k):
    """Mean of the last k valid observations per pixel along time (NaN where none)."""
    a = ctx.values
    s, n = np.zeros(a.shape[1:]), np.zeros(a.shape[1:])
    for t in range(a.shape[0] - 1, -1, -1):
        v = np.isfinite(a[t]) & (n < k)
        s[v] += a[t][v]
        n[v] += 1
    with np.errstate(invalid="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def deltas(ctx, p):
    p0 = np.nan_to_num(p.values[0], nan=0.5)
    return {k: np.nan_to_num(last_k(ctx, k) - p0) for k in KS}


def fit_one(args):
    tf, pf = args
    try:
        targ, pred, ctx, tgt, p = load(tf, pf)
    except Exception:
        return None
    lc = targ.esawc_lc.transpose(*tgt.dims[1:]).values if "esawc_lc" in targ else None
    if lc is not None and lc.ndim == 3:
        lc = lc[0]
    veg = np.isin(lc, VEG) if lc is not None else np.ones(tgt.shape[1:], bool)
    e = tgt.values - np.nan_to_num(p.values, nan=0.5)
    m = np.isfinite(e) & veg[None]
    e = np.where(m, e, 0.0)
    out = {"ee": float((e * e).sum()), "n": int(m.sum())}
    for k, d in deltas(ctx, p).items():
        dd = np.broadcast_to(d[None], e.shape) * m
        out[f"ed{k}"] = float((e * dd).sum())
        out[f"dd{k}"] = float((dd * dd).sum())
    targ.close(); pred.close()
    return out


def write_one(args):
    tf, pf, of, k, alpha = args
    targ, pred, ctx, tgt, p = load(tf, pf)
    d = deltas(ctx, p)[k]
    shifted = pred.ndvi_pred.transpose("time", *tgt.dims[1:]) + alpha * d[None]
    out = pred.copy()
    out["ndvi_pred"] = shifted.transpose(*pred.ndvi_pred.dims)
    of.parent.mkdir(parents=True, exist_ok=True)
    out.load().to_netcdf(of)
    targ.close(); pred.close()


def pairs(pred_root, split):
    for tf in sorted((GEN / split).glob("*/*.nc")):
        pf = Path(pred_root) / split / tf.parent.name / tf.name
        if pf.is_file():
            yield tf, pf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "write"])
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    fj = Path(str(a.pred).rstrip("/") + "_anchor.json")
    if a.cmd == "fit":
        with ProcessPoolExecutor(a.workers) as pool:
            res = [r for r in pool.map(fit_one, pairs(a.pred, "val_chopped"), chunksize=4) if r]
        tot = {key: sum(r[key] for r in res) for key in res[0]}
        cand = {}
        for k in KS:
            al = float(np.clip(tot[f"ed{k}"] / tot[f"dd{k}"], 0, 1))
            sse = tot["ee"] - 2 * al * tot[f"ed{k}"] + al * al * tot[f"dd{k}"]
            cand[k] = {"alpha": al, "rmse_pixel": float(np.sqrt(sse / tot["n"]))}
        k = min(cand, key=lambda q: cand[q]["rmse_pixel"])
        summ = {"pred": a.pred, "n_cubes": len(res), "rmse_pixel_raw": float(np.sqrt(tot["ee"] / tot["n"])),
                "candidates": cand, "K": k, "alpha": cand[k]["alpha"]}
        fj.write_text(json.dumps(summ, indent=1))
        print(json.dumps(summ, indent=1), flush=True)
    else:
        f = json.loads(fj.read_text())
        for s in SPLITS:
            jobs = [(tf, pf, Path(a.out) / s / tf.parent.name / tf.name, f["K"], f["alpha"])
                    for tf, pf in pairs(a.pred, s)]
            with ProcessPoolExecutor(a.workers) as pool:
                list(pool.map(write_one, jobs, chunksize=8))
            print(f"{s}: wrote {len(jobs)} cubes (K={f['K']}, alpha={f['alpha']:.3f})", flush=True)


if __name__ == "__main__":
    main()
