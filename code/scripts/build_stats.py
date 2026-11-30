"""Offline pass over EarthNet2021 (CPU job).

pass1: from the 98% training split only -> per-tile monthly E-OBS climatology,
       per-band (R,G,B,NIR) mean/std over valid pixels, DEM mean/std.  -> stats/stats.npz
pass2: per-cube weather features (clim, anom, stress; see data/weather.py) for every cube
       in the given splits.                                            -> stats/weather_<split>.npz
"""
from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.cubes import EN21_ROOT, list_cubes, train_val_split  # noqa: E402
from data.earthnet2021 import BAND_ORDER, invalid_mask  # noqa: E402
from data.weather import ClimAccumulator, cube_features, to_physical  # noqa: E402

STATS_DIR = "/nfs-stor/diaa.abuhani/eojepa/stats"


def _pass1_chunk(paths):
    acc = ClimAccumulator()
    b = np.zeros((3, 4))  # count, sum, sumsq per band
    d = np.zeros(3)
    for p in paths:
        try:
            z = np.load(p)
            hrd = z["highresdynamic"][::2, ::2]  # spatial subsample for band stats
            ok = ~invalid_mask(hrd)              # (64, 64, 30)
            for k, c in enumerate(BAND_ORDER):
                v = hrd[:, :, c, :].astype(np.float64)[ok]
                b[0, k] += v.size; b[1, k] += v.sum(); b[2, k] += (v ** 2).sum()
            dem = z["highresstatic"][..., 0].astype(np.float64) * 4000 - 2000
            d += [dem.size, dem.sum(), (dem ** 2).sum()]
            acc.add(p, to_physical(z["mesodynamic"]))
        except Exception as e:  # corrupt/partial file: report, skip
            print(f"skip {p}: {e}", flush=True)
    return acc, b, d


def _pass2_one(args):
    p, clim = args
    try:
        z = np.load(p)
        return Path(p).stem, cube_features(p, to_physical(z["mesodynamic"]), clim)
    except Exception as e:
        print(f"skip {p}: {e}", flush=True)
        return Path(p).stem, None


def chunks(xs, n):
    k = max(1, len(xs) // n)
    return [xs[i:i + k] for i in range(0, len(xs), k)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=EN21_ROOT)
    ap.add_argument("--out", default=STATS_DIR)
    ap.add_argument("--splits", nargs="+", default=["train"])
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N cubes")
    ap.add_argument("--skip_pass1", action="store_true", help="reuse stats.npz climatology (e.g. for test splits)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    if a.skip_pass1:
        s = np.load(out / "stats.npz")
        clim = {k: s[k] for k in ("tiles", "mean", "std", "g_mean", "g_std", "var_mean", "var_std", "count")}
        print(f"pass1 skipped: climatology from {out / 'stats.npz'} ({len(clim['tiles'])} tiles)", flush=True)
    else:
        clim = pass1(a, out)
    pass2(a, out, clim)


def pass1(a, out):
    tr, val = train_val_split(a.root)
    if a.limit:
        tr = tr[:a.limit]
    print(f"pass1 on {len(tr)} train cubes ({len(val)} held out)", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        res = pool.map(_pass1_chunk, chunks(tr, a.workers * 4))
    acc, b, d = ClimAccumulator(), 0, 0
    for r in res:
        acc.merge(r[0]); b = b + r[1]; d = d + r[2]
    clim = acc.finalize()
    bm = b[1] / b[0]; bs = np.sqrt(b[2] / b[0] - bm ** 2)
    dm = d[1] / d[0]; ds = np.sqrt(d[2] / d[0] - dm ** 2)
    np.savez(out / "stats.npz", band_mean=bm.astype(np.float32), band_std=bs.astype(np.float32),
             dem_mean=np.float32(dm), dem_std=np.float32(ds), n_train=len(tr), **clim)
    print(f"pass1 done {time.time()-t0:.0f}s  tiles={len(clim['tiles'])}  band_mean={bm.round(4)} "
          f"band_std={bs.round(4)}  dem={dm:.0f}+-{ds:.0f}  var_mean={clim['var_mean'].round(2)}", flush=True)
    return clim


def pass2(a, out, clim):
    for split in a.splits:
        cubes = list_cubes(split, a.root)
        if a.limit:
            cubes = cubes[:a.limit]
        t0 = time.time()
        with Pool(a.workers) as pool:
            res = [r for r in pool.imap_unordered(_pass2_one, [(p, clim) for p in cubes], chunksize=8)
                   if r[1] is not None]
        names = np.array([r[0] for r in res])
        feats = {k: np.stack([r[1][k] for r in res]) for k in ("clim", "anom", "stress")}
        np.savez(out / f"weather_{split}.npz", names=names, **feats)
        print(f"pass2 {split}: {len(names)} cubes, {time.time()-t0:.0f}s  "
              f"anom std={feats['anom'].std((0, 1)).round(2)}  stress mean={feats['stress'].mean((0, 1)).round(2)}",
              flush=True)


if __name__ == "__main__":
    main()
