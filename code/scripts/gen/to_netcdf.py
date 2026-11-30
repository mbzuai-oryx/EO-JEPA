"""Write v2 NDVI forecasts (scripts/gen/eval_v2_gen.py --predict, per-cube .npz) as the NetCDF files the official
GreenEarthNet eval.py reads: <out>/<split>/<season>/<cube>.nc with ndvi_pred (time, lat, lon), time = the target
cube's 20 forecast frames (5-daily S2 grid, frames 10..29), lat / lon copied from the target. Runs in the baseline env
(xarray + netCDF4). --key oracle writes the oracle read-out instead of the forecast."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import xarray as xr

GEN = Path("/nfs-stor/diaa.abuhani/eojepa/data/greenearthnet")


def one(args):
    npz, split, src, out, key = args
    rel = npz.relative_to(src / split).with_suffix(".nc")
    if rel.parts[0] == split:                      # eval_v2_gen writes <src>/<split>/<meta name>, which starts with <split>
        rel = Path(*rel.parts[1:])
    dst = out / split / rel
    if dst.exists():
        return
    targ = xr.open_dataset(GEN / split / rel)
    t = targ.time.isel(time=slice(4, None, 5)).isel(time=slice(10, None))
    x = np.load(npz)[key].astype(np.float32)
    dst.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset({"ndvi_pred": (("time", "lat", "lon"), x)},
               coords={"time": t.values, "lat": targ.lat.values, "lon": targ.lon.values}).to_netcdf(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/nfs-stor/diaa.abuhani/eojepa/preds/v2_gen")
    ap.add_argument("--out", default="/nfs-stor/diaa.abuhani/eojepa/preds/v2_gen_nc")
    ap.add_argument("--splits", nargs="+", default=["val_chopped", "ood-t_chopped", "ood-s_chopped", "ood-st_chopped"])
    ap.add_argument("--key", default="ndvi_mean")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    for s in a.splits:
        jobs = [(p, s, src, out, a.key) for p in sorted((src / s).rglob("*.npz"))]
        with ProcessPoolExecutor(a.workers) as ex:
            list(ex.map(one, jobs, chunksize=32))
        print(f"{s}: {len(jobs)} cubes -> {out / s}", flush=True)


if __name__ == "__main__":
    main()
