"""Per-cube ERA5 forcing for GreenEarthNet (phase A2, CPU; after scripts/gen/download_era5_daily.py).

For every cube (same order as data/greenearthnet.list_split, i.e. as the latents): the 18 daily ERA5 fields at the
nearest 0.25 deg *land* cell (land-sea mask >= 0.5; the global benchmark also uses the containing ERA5 cell) for
90 antecedent days + the cube's 150 days, then the per-step forcing features of data/greenearthnet.step_forcing.
Outputs under gen/weather/: <split>_daily.npy (N, 240, 18), <split>_forcing.npy (N, 15, 187), <split>_eobs.npy
(N, 150, 8) (GreenEarthNet's own E-OBS, for the equal-input variant), <split>_names.json; stats.npz = per-feature
mean / std of the training forcing (normalisation is fitted on the training split only).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, "/nfs-stor/diaa.abuhani/eojepa/pylib")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cdsapi  # noqa: E402
import h5py  # noqa: E402
from data.greenearthnet import GEN_ROOT, HIST, WORK, list_split, read_cube, step_forcing  # noqa: E402

ERA5 = Path("/nfs-stor/diaa.abuhani/eojepa/era5")
SPLITS = ["train", "val_chopped", "ood-t_chopped", "ood-s_chopped", "ood-st_chopped", "iid_chopped"]


def land_sea_mask():
    f = ERA5 / "lsm.nc"
    if not f.exists():
        cdsapi.Client(quiet=True).retrieve("reanalysis-era5-single-levels", {
            "product_type": ["reanalysis"], "variable": ["land_sea_mask"], "year": ["2020"], "month": ["01"],
            "day": ["01"], "time": ["00:00"], "area": [72, -25, 34, 45], "data_format": "netcdf",
            "download_format": "unarchived"}, str(f))
    with h5py.File(f) as h:
        return np.asarray(h["lsm"]).squeeze().astype(np.float32)


def load_daily():
    files = sorted((ERA5 / "daily").glob("*.npz"))
    first = dt.date.fromisoformat(files[0].stem + "-01")
    xs = []
    for f in files:
        z = np.load(f)
        xs.append(z["x"])
        lat, lon = z["lat"], z["lon"]
    return np.concatenate(xs), first, lat, lon


def meta(path):
    c = read_cube(path, pixels=False)
    return c["lat"], c["lon"], c["start"].isoformat(), c["eobs"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    out = WORK / "weather"
    out.mkdir(parents=True, exist_ok=True)
    X, first, lat, lon = load_daily()                                   # (D, 18, lat, lon)
    lsm = land_sea_mask()
    assert lsm.shape == X.shape[2:], (lsm.shape, X.shape)
    land = np.argwhere(lsm >= 0.5)
    print(f"ERA5 daily {X.shape} from {first}, land cells {len(land)}", flush=True)
    for split in a.splits:
        paths = list_split(split)
        if not paths:
            print(f"{split}: no files, skipped", flush=True)
            continue
        with ProcessPoolExecutor(a.workers) as ex:
            mt = list(ex.map(meta, paths, chunksize=64))
        N = len(paths)
        daily = np.full((N, HIST + 150, 18), np.nan, np.float32)
        for i, (la, lo, start, _) in enumerate(mt):
            iy = np.argmin((lat[land[:, 0]] - la) ** 2 + ((lon[land[:, 1]] - lo) * np.cos(np.deg2rad(la))) ** 2)
            r, c = land[iy]
            d0 = (dt.date.fromisoformat(start) - first).days - HIST
            lo_, hi = max(d0, 0), min(d0 + HIST + 150, X.shape[0])
            if hi > lo_:
                daily[i, lo_ - d0:hi - d0] = X[lo_:hi, :, r, c]
        forcing = np.stack([step_forcing(d) for d in daily])
        np.save(out / f"{split}_daily.npy", daily)
        np.save(out / f"{split}_forcing.npy", forcing)
        np.save(out / f"{split}_eobs.npy", np.stack([m[3] for m in mt]).astype(np.float32))
        (out / f"{split}_names.json").write_text(json.dumps([str(Path(p).relative_to(GEN_ROOT)) for p in paths]))
        miss = float(np.isnan(daily[:, :, 0]).mean())
        print(f"{split}: {N} cubes, forcing {forcing.shape}, missing days {miss:.4f}", flush=True)
        if split == "train":
            f = forcing.reshape(-1, forcing.shape[-1])
            mu, sd = np.nanmean(f, 0), np.nanstd(f, 0)
            np.savez(out / "stats.npz", mean=mu.astype(np.float32), std=np.where(sd > 1e-6, sd, 1.0).astype(np.float32))


if __name__ == "__main__":
    main()
