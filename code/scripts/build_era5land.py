"""ERA5-Land daily drivers for every EarthNet2021 cube (CPU job; after scripts/download_era5land.py).

Daily channels, from the 00/06/12/18 UTC fields:
  0 ssrd      surface solar radiation, daily total (MJ m-2): the 00 UTC value of the next day (ERA5-Land
              accumulates from 00 UTC, so 00 UTC holds the previous day's total; checked on 2018-06-01)
  1 vpd_mean  vapour-pressure deficit (kPa), mean of the 4 times: es(T2m) - es(Td2m), Tetens
  2 vpd_max   vapour-pressure deficit (kPa), max of the 4 times (12 UTC is near the daily peak in Europe)
  3-6 sm1..4  volumetric soil water, layers 0-7, 7-28, 28-100, 100-289 cm (m3 m-3), daily mean
Per cube: a 10 x 10 grid at 10.24 km (ERA5-Land is 0.1 deg, ~9 km) covering the same 102.4 km window as
the EN21 mesoscale field, centred on the cube (geolocated like the EarthNet toolkit), bilinear in lat/lon;
days = 90 antecedent days before the cube's first day + its 150 days = 240.
Output under era5land/: <split>.npy (N, 240, 7, 10, 10) float16 physical units (NaN = sea / no data),
<split>_names.npy, and stats.npz (per-channel mean/std over the training cubes).
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, "/nfs-stor/diaa.abuhani/eojepa/pylib")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import h5py  # noqa: E402
from pyproj import Transformer  # noqa: E402

from data.cubes import EN21_ROOT, _coords, cube_name, list_cubes, parse_name, train_val_split  # noqa: E402
from scripts.extract_tessera import cube_lonlat  # noqa: E402

ROOT = Path("/nfs-stor/diaa.abuhani/eojepa/era5land")
CHANNELS = ["ssrd", "vpd_mean", "vpd_max", "sm1", "sm2", "sm3", "sm4"]
# --set full: the ERA5-only action (no E-OBS), base + extra downloads. Daily min/max are taken over the
# 4 samples per day (00/06/12/18 UTC), so they approximate the true extremes.
CHANNELS_FULL = ["t2m_mean", "t2m_min", "t2m_max", "vpd_mean", "vpd_max", "ssrd", "tp", "evap", "sp", "wind",
                 "swe", "sm1", "sm2", "sm3", "sm4"]
HIST, N_DAYS, GRID, STEP_KM = 90, 150, 10, 10.24
DAY0 = dt.date(2016, 1, 1)


def es_kpa(t_c):
    return 0.6108 * np.exp(17.27 * t_c / (t_c + 237.3))


def load_daily():
    """All months -> daily (D, 7, lat, lon) float16, plus lat (descending) and lon vectors."""
    files = sorted((ROOT / "raw").glob("*.nc"))
    hourly = {k: [] for k in ("t2m", "d2m", "ssrd", "swvl1", "swvl2", "swvl3", "swvl4")}
    times = []
    for f in files:
        with h5py.File(f) as h:
            tv = "valid_time" if "valid_time" in h else "time"
            times.append(np.asarray(h[tv]))
            lat, lon = np.asarray(h["latitude"]), np.asarray(h["longitude"])
            for k in hourly:
                x = np.asarray(h[k]).astype(np.float32)
                fv = h[k].attrs.get("_FillValue")
                if fv is not None:
                    x[x == np.float32(fv)] = np.nan
                sf, ao = h[k].attrs.get("scale_factor"), h[k].attrs.get("add_offset")
                if sf is not None:
                    x = x * np.float32(sf) + np.float32(ao if ao is not None else 0)
                hourly[k].append(x)
    t = np.concatenate(times)
    order = np.argsort(t)
    t = t[order]
    for k in hourly:
        hourly[k] = np.concatenate(hourly[k])[order]
    assert np.all(np.diff(t) == 6 * 3600), "expected contiguous 6-hourly steps"
    first = dt.datetime.utcfromtimestamp(int(t[0]))
    assert first.hour == 0 and first.date() == DAY0, first
    D = len(t) // 4 - 1                                           # last day lacks the next-day radiation total
    H = lambda k: hourly[k][: 4 * D].reshape(D, 4, *hourly[k].shape[1:])
    vpd = es_kpa(H("t2m") - 273.15) - es_kpa(H("d2m") - 273.15)
    out = np.stack([hourly["ssrd"][4:4 * D + 4:4] / 1e6,           # 00 UTC of day d+1 = total of day d
                    vpd.mean(1), vpd.max(1),
                    H("swvl1").mean(1), H("swvl2").mean(1), H("swvl3").mean(1), H("swvl4").mean(1)], 1)
    return out.astype(np.float16), lat, lon


def _read_var(files, key):
    """One variable across monthly files -> (T, lat, lon) float32 sorted by time, times, lat, lon."""
    xs, ts = [], []
    for f in files:
        with h5py.File(f) as h:
            tv = "valid_time" if "valid_time" in h else "time"
            ts.append(np.asarray(h[tv])); lat, lon = np.asarray(h["latitude"]), np.asarray(h["longitude"])
            x = np.asarray(h[key]).astype(np.float32)
            fv = h[key].attrs.get("_FillValue")
            if fv is not None:
                x[x == np.float32(fv)] = np.nan
            sf, ao = h[key].attrs.get("scale_factor"), h[key].attrs.get("add_offset")
            if sf is not None:
                x = x * np.float32(sf) + np.float32(ao if ao is not None else 0)
            xs.append(x)
    t = np.concatenate(ts); o = np.argsort(t)
    return np.concatenate(xs)[o], t[o], lat, lon


def load_daily_full():
    """Base + extra downloads -> daily (D, 15, lat, lon) float16 in CHANNELS_FULL order (variable by variable
    to bound memory). Units: degC, kPa, MJ m-2, mm, mm (evaporation positive), hPa, m s-1, m water, m3 m-3."""
    fb, fe = sorted((ROOT / "raw").glob("*.nc")), sorted((ROOT / "raw_extra").glob("*.nc"))
    assert [f.name for f in fb] == [f.name for f in fe], "base and extra downloads must cover the same months"
    t2m, t, lat, lon = _read_var(fb, "t2m")
    assert np.all(np.diff(t) == 6 * 3600) and dt.datetime.utcfromtimestamp(int(t[0])).date() == DAY0
    D = len(t) // 4 - 1
    day = lambda x: x[: 4 * D].reshape(D, 4, *x.shape[1:])
    acc = lambda x: x[4:4 * D + 4:4]                                    # 00 UTC of d+1 = total of day d
    out = np.empty((D, len(CHANNELS_FULL), len(lat), len(lon)), np.float16)
    tc = day(t2m) - 273.15
    out[:, 0], out[:, 1], out[:, 2] = tc.mean(1), tc.min(1), tc.max(1)
    d2m, *_ = _read_var(fb, "d2m")
    vpd = es_kpa(tc) - es_kpa(day(d2m) - 273.15)
    out[:, 3], out[:, 4] = vpd.mean(1), vpd.max(1)
    del t2m, d2m, tc, vpd
    x, *_ = _read_var(fb, "ssrd"); out[:, 5] = acc(x) / 1e6
    x, *_ = _read_var(fe, "tp"); out[:, 6] = acc(x) * 1000
    x, *_ = _read_var(fe, "e"); out[:, 7] = -acc(x) * 1000
    x, *_ = _read_var(fe, "sp"); out[:, 8] = day(x).mean(1) / 100
    u, *_ = _read_var(fe, "u10"); v, *_ = _read_var(fe, "v10"); out[:, 9] = np.sqrt(day(u) ** 2 + day(v) ** 2).mean(1)
    del u, v
    x, *_ = _read_var(fe, "sd"); out[:, 10] = day(x).mean(1)
    for i, k in enumerate(("swvl1", "swvl2", "swvl3", "swvl4")):
        x, *_ = _read_var(fb, k); out[:, 11 + i] = day(x).mean(1)
    return out, lat, lon


def cube_grid(path):
    """Lon/lat of the 10 x 10 grid (row 0 = north) centred on the cube, spanning the mesoscale window."""
    lon, lat = cube_lonlat(path)
    lon_c, lat_c = float(lon[128, 128]), float(lat[128, 128])
    tile = Path(cube_name(path)).stem.split("_")[0]
    tr = Transformer.from_crs(_coords()[tile]["EPSG"], 4326, always_xy=True)
    xc, yc = tr.transform(lon_c, lat_c, direction="INVERSE")
    off = (np.arange(GRID) - (GRID - 1) / 2) * STEP_KM * 1000
    X, Y = np.meshgrid(xc + off, yc - off)
    return tr.transform(X, Y)


G = {}


def _init(daily, lat, lon):
    G["daily"], G["lat"], G["lon"] = daily, lat, lon


def one(path):
    glon, glat = cube_grid(path)
    return sample(glon, glat, (parse_name(path)["start"] - DAY0).days - HIST)


def sample(glon, glat, d0):
    """Bilinear ERA5-Land drivers at grid points (glon, glat) for days d0 .. d0 + HIST + N_DAYS (index into the
    daily array)."""
    daily, lat, lon = G["daily"], G["lat"], G["lon"]
    fi = (lat[0] - np.asarray(glat)) / (lat[0] - lat[1])           # fractional row (lat descending)
    fj = (np.asarray(glon) - lon[0]) / (lon[1] - lon[0])
    i0, j0 = np.floor(fi).astype(int), np.floor(fj).astype(int)
    wi, wj = fi - i0, fj - j0
    i0 = np.clip(i0, 0, len(lat) - 2); j0 = np.clip(j0, 0, len(lon) - 2)
    x = daily[d0:d0 + HIST + N_DAYS].astype(np.float32)             # (240, 7, lat, lon)
    q = lambda di, dj: x[:, :, i0 + di, j0 + dj]
    v = [q(0, 0), q(0, 1), q(1, 0), q(1, 1)]
    w = [(1 - wi) * (1 - wj), (1 - wi) * wj, wi * (1 - wj), wi * wj]
    num = sum(np.nan_to_num(a) * (b * np.isfinite(a)) for a, b in zip(v, w))
    den = sum(b * np.isfinite(a) for a, b in zip(v, w))
    out = np.where(den > 0.25, num / np.maximum(den, 1e-6), np.nan)  # renormalise over land neighbours
    return out.astype(np.float16)                                   # (240, 7, 10, 10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "iid_test_split", "ood_test_split"])
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--set", default="base", choices=["base", "full"],
                    help="full = ERA5-only 15-channel action (writes era5land/full/)")
    ap.add_argument("--windows", nargs="*", default=[], help="EO-WM benchmark windows instead of splits "
                    "(seasonal extreme): writes <bench>_windows.npy keyed by window uid")
    a = ap.parse_args()
    t0 = time.time()
    full = a.set == "full"
    out_dir = ROOT / "full" if full else ROOT
    out_dir.mkdir(parents=True, exist_ok=True)
    channels = CHANNELS_FULL if full else CHANNELS
    daily, lat, lon = load_daily_full() if full else load_daily()
    print(f"daily drivers {daily.shape} ({DAY0} + {daily.shape[0]} days) loaded in {(time.time()-t0)/60:.1f} min",
          flush=True)
    if a.windows:
        from eval.windows import load_windows, window_path
        for bench in a.windows:
            wins = load_windows(bench)
            t0 = time.time()
            with Pool(a.workers, initializer=_init, initargs=(daily, lat, lon)) as pool:
                arr = np.stack(pool.map(one, [window_path(w) for w in wins], chunksize=8))
            np.save(out_dir / f"{bench}_windows.npy", arr)
            np.save(out_dir / f"{bench}_windows_names.npy", np.array([w["uid"] for w in wins]))
            print(f"{bench} windows: {arr.shape}, {(time.time()-t0)/60:.1f} min, NaN fraction {np.isnan(arr).mean():.3f}",
                  flush=True)
        return
    for split in a.splits:
        paths = list_cubes(split, EN21_ROOT)[: a.limit or None]
        t0 = time.time()
        with Pool(a.workers, initializer=_init, initargs=(daily, lat, lon)) as pool:
            arr = np.stack(pool.map(one, paths, chunksize=16))
        np.save(out_dir / f"{split}.npy", arr)
        np.save(out_dir / f"{split}_names.npy", np.array([Path(p).stem for p in paths]))
        print(f"{split}: {arr.shape}, {(time.time()-t0)/60:.1f} min, NaN fraction {np.isnan(arr).mean():.3f}", flush=True)
        if split == "train":
            tr = set(Path(p).stem for p in train_val_split()[0])
            sel = np.array([Path(p).stem in tr for p in paths])
            x = arr[sel][:, :, :, ::3, ::3].astype(np.float32)          # subsample space for the stats
            mean = np.nanmean(x, axis=(0, 1, 3, 4)); std = np.nanstd(x, axis=(0, 1, 3, 4))
            np.savez(out_dir / "stats.npz", channels=np.array(channels), mean=mean, std=std)
            print("  channel mean", dict(zip(channels, mean.round(3))), "std", dict(zip(channels, std.round(3))),
                  flush=True)


if __name__ == "__main__":
    main()
