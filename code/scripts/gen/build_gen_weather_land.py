"""Per-cube ERA5-Land forcing for GreenEarthNet (user, 2026-10-17: ERA5-Land 0.1 deg replaces ERA5 0.25 deg as the
v2 action; after scripts/download_era5land.py for both variable sets, 2016-01 .. 2022-12).

Daily fields: the 15 ERA5-Land channels of v1 (scripts/build_era5land.load_daily_full: t2m mean/min/max, VPD
mean/max, ssrd, tp, evaporation, sp, wind, snow water, soil water layers 1-4; from 00/06/12/18 UTC, accumulations
from the next day's 00 UTC) at the cube centre (bilinear over land neighbours, nearest land cell if all four are
sea), plus total cloud cover, which ERA5-Land lacks, from the ERA5 0.25 deg per-cube series (gen/weather/, same cube
order). Window statistics as for ERA5 (data/greenearthnet.step_forcing), sums of ssrd, tp and evaporation:
16 x 5 + 3 = 83 per window, forcing (N, 15, 2 x 83 + 1 = 167). Outputs under gen/weather_era5land/: <split>_daily.npy
(N, 240, 16), <split>_forcing.npy, <split>_names.json, fields.json, stats.npz (training split only).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/nfs-stor/diaa.abuhani/eojepa/pylib")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.greenearthnet import FIELDS, HIST, WORK, step_forcing  # noqa: E402
import scripts.build_era5land as bel  # noqa: E402
from scripts.build_era5land import CHANNELS_FULL, DAY0, load_daily_full  # noqa: E402

SPLITS = ["train", "val_chopped", "ood-t_chopped", "ood-s_chopped", "ood-st_chopped", "iid_chopped"]
LAND_FIELDS = CHANNELS_FULL + ["tcc_mean"]
SUMS = [LAND_FIELDS.index(k) for k in ("ssrd", "tp", "evap")]
OUT = WORK / "weather_era5land"


def cell_weights(lat, lon, la, lo, land):
    """Bilinear (rows, cols, weights) at (la, lo) over land neighbours; nearest land cell if none."""
    fi = (lat[0] - la) / (lat[0] - lat[1])
    fj = (lo - lon[0]) / (lon[1] - lon[0])
    i0, j0 = int(np.clip(np.floor(fi), 0, len(lat) - 2)), int(np.clip(np.floor(fj), 0, len(lon) - 2))
    wi, wj = fi - i0, fj - j0
    cand = [(i0, j0, (1 - wi) * (1 - wj)), (i0, j0 + 1, (1 - wi) * wj), (i0 + 1, j0, wi * (1 - wj)), (i0 + 1, j0 + 1, wi * wj)]
    cand = [(i, j, w) for i, j, w in cand if land[i, j] and w > 0]
    if not cand:
        ii, jj = np.nonzero(land)
        k = np.argmin((lat[ii] - la) ** 2 + ((lon[jj] - lo) * np.cos(np.deg2rad(la))) ** 2)
        cand = [(ii[k], jj[k], 1.0)]
    s = sum(w for *_, w in cand)
    return [(i, j, w / s) for i, j, w in cand]


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    ap.add_argument("--era5land_root", default="", help="test: a root with raw/ + raw_extra/ subsets")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    OUT = Path(a.out)
    if a.era5land_root:
        bel.ROOT = Path(a.era5land_root)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    daily, lat, lon = load_daily_full()                                 # (D, 15, lat, lon) float16 from DAY0
    land = np.isfinite(daily[:31, 0].astype(np.float32)).all(0)
    print(f"ERA5-Land daily {daily.shape} from {DAY0} (to {DAY0 + dt.timedelta(days=daily.shape[0] - 1)}), "
          f"land cells {int(land.sum())}, {(time.time() - t0) / 60:.1f} min", flush=True)
    tcc = FIELDS.index("tcc_mean")
    (OUT / "fields.json").write_text(json.dumps({"fields": LAND_FIELDS, "sums": SUMS}))
    for split in a.splits:
        meta = json.loads((WORK / "latents" / f"{split}_meta.json").read_text())
        names = json.loads((WORK / "weather" / f"{split}_names.json").read_text())
        assert meta["name"] == names, f"{split}: latent / ERA5 cube order differ"
        era5 = np.load(WORK / "weather" / f"{split}_daily.npy", mmap_mode="r")
        N = len(names)
        out = np.full((N, HIST + 150, len(LAND_FIELDS)), np.nan, np.float32)
        for n in range(N):
            d0 = (dt.date.fromisoformat(meta["start"][n]) - DAY0).days - HIST
            lo_, hi = max(d0, 0), min(d0 + HIST + 150, daily.shape[0])
            if hi > lo_:
                cw = cell_weights(lat, lon, meta["lat"][n], meta["lon"][n], land)
                out[n, lo_ - d0:hi - d0, :15] = sum(w * daily[lo_:hi, :, i, j].astype(np.float32) for i, j, w in cw)
            out[n, :, 15] = era5[n, :, tcc]
        forcing = np.stack([step_forcing(d, sums=SUMS) for d in out])
        np.save(OUT / f"{split}_daily.npy", out)
        np.save(OUT / f"{split}_forcing.npy", forcing)
        (OUT / f"{split}_names.json").write_text(json.dumps(names))
        miss = float(np.isnan(out[:, :, 0]).mean())
        print(f"{split}: {N} cubes, forcing {forcing.shape}, missing days {miss:.4f}, "
              f"field means {dict(zip(LAND_FIELDS, np.nanmean(out, (0, 1)).round(3)))}", flush=True)
        if split == "train" and OUT == WORK / "weather_era5land":
            f = forcing.reshape(-1, forcing.shape[-1])
            mu, sd = np.nanmean(f, 0), np.nanstd(f, 0)
            np.savez(OUT / "stats.npz", mean=mu.astype(np.float32), std=np.where(sd > 1e-6, sd, 1.0).astype(np.float32))


if __name__ == "__main__":
    main()
