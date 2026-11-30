"""PASTIS side inputs for the early-season crop-mapping benchmark (CPU job; eval_pastis.py reads them).

--static      per patch: centre lat/lon and a 128 x 128 elevation map on the patch's own 10 m pixel grid, from
              the Lambert-93 footprint in metadata.geojson (corners NW, NE, SE, SW; pixel centres bilinear
              between them). Elevation: Copernicus DEM GLO-30 (1 deg COG tiles streamed from the public AWS
              bucket, bilinear; sea / missing -> 0 m). Writes pastis/static.npz: ids, fold, latlon (N, 2),
              dem (N, 128, 128) float32 metres.
--era START   ERA5-Land drivers of the ERA5-only action (era5land/full convention: 90 antecedent days + the 150
              days of the window, 15 channels, 10 x 10 grid at 10.24 km centred on the patch, bilinear) for the
              window starting START (YYYY-MM-DD). Writes era5land/full/pastis_<START>.npy + _names.npy.
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, "/nfs-stor/diaa.abuhani/eojepa/pylib")                 # pyproj, tifffile, h5py
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tifffile  # noqa: E402
from pyproj import Transformer  # noqa: E402

from scripts.extract_tessera import fetch  # noqa: E402

PASTIS = Path("/nfs-stor/diaa.abuhani/geojepa/data/PASTIS")
OUT = Path("/nfs-stor/diaa.abuhani/eojepa/pastis")
DEM_URL = "https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif"
PX = 128
L93 = 2154


def patches():
    """[(id, fold, corners (4, 2) Lambert-93 NW, NE, SE, SW)] in metadata order."""
    d = json.loads((PASTIS / "metadata.geojson").read_text())
    ring = lambda g: g["coordinates"][0][0] if g["type"] == "MultiPolygon" else g["coordinates"][0]
    return [(int(f["properties"]["ID_PATCH"]), int(f["properties"]["Fold"]),
             np.asarray(ring(f["geometry"])[:4], dtype=np.float64)) for f in d["features"]]


def pixel_xy(c):
    """(PX, PX) Lambert-93 x, y of the pixel centres (row 0 = north), bilinear between the corners."""
    u = (np.arange(PX) + 0.5) / PX
    U, V = np.meshgrid(u, u)                                     # U along columns (east), V along rows (south)
    w = [(1 - U) * (1 - V), U * (1 - V), U * V, (1 - U) * V]     # NW, NE, SE, SW
    return sum(wi * c[i, 0] for i, wi in enumerate(w)), sum(wi * c[i, 1] for i, wi in enumerate(w))


def dem_name(lat_i, lon_i):
    return (f"Copernicus_DSM_COG_10_{'N' if lat_i >= 0 else 'S'}{abs(lat_i):02d}_00_"
            f"{'E' if lon_i >= 0 else 'W'}{abs(lon_i):03d}_00_DEM")


def dem_tile(key):
    """(lat_i, lon_i) -> (key, elevation array, lon0, lat0, dlon, dlat) or (key, None, ...) if absent (sea)."""
    n = dem_name(*key)
    try:
        with tifffile.TiffFile(io.BytesIO(fetch(DEM_URL.format(n=n), tries=4))) as t:
            p = t.pages[0]
            z = p.asarray().astype(np.float32)
            sx, sy = p.tags["ModelPixelScaleTag"].value[:2]
            x0, y0 = p.tags["ModelTiepointTag"].value[3:5]
        return key, z, x0, y0, sx, sy
    except Exception as e:
        print(f"  DEM {n}: {e}", flush=True)
        return key, None, 0, 0, 1, 1


def static(workers):
    ps = patches()
    to_ll = Transformer.from_crs(L93, 4326, always_xy=True)
    lonlat = []
    for _, _, c in ps:
        X, Y = pixel_xy(c)
        lon, lat = to_ll.transform(X, Y)
        lonlat.append((np.asarray(lon), np.asarray(lat)))
    keys = sorted({(int(np.floor(la[r, c])), int(np.floor(lo[r, c]))) for lo, la in lonlat
                   for r in (0, PX - 1) for c in (0, PX - 1)})      # corners: a patch spans at most 4 tiles
    print(f"{len(ps)} patches, {len(keys)} DEM tiles", flush=True)
    with Pool(min(workers, len(keys))) as pool:
        tiles = {k: rest for k, *rest in pool.map(dem_tile, keys)}
    dem = np.zeros((len(ps), PX, PX), np.float32)
    for i, (lon, lat) in enumerate(lonlat):
        ki, kj = np.floor(lat).astype(int), np.floor(lon).astype(int)
        for key in set(zip(ki.ravel().tolist(), kj.ravel().tolist())):
            z, x0, y0, sx, sy = tiles.get(key, (None,) * 5)
            m = (ki == key[0]) & (kj == key[1])
            if z is None:
                continue
            fr = (y0 - lat[m]) / sy - 0.5                         # fractional row / col of pixel centres
            fc = (lon[m] - x0) / sx - 0.5
            r0 = np.clip(np.floor(fr).astype(int), 0, z.shape[0] - 2)
            c0 = np.clip(np.floor(fc).astype(int), 0, z.shape[1] - 2)
            wr, wc = np.clip(fr - r0, 0, 1), np.clip(fc - c0, 0, 1)
            dem[i][m] = ((1 - wr) * (1 - wc) * z[r0, c0] + (1 - wr) * wc * z[r0, c0 + 1]
                         + wr * (1 - wc) * z[r0 + 1, c0] + wr * wc * z[r0 + 1, c0 + 1])
    dem = np.nan_to_num(dem)
    latlon = np.array([(la[PX // 2, PX // 2], lo[PX // 2, PX // 2]) for lo, la in lonlat], np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "static.npz", ids=np.array([p[0] for p in ps]), fold=np.array([p[1] for p in ps]),
             latlon=latlon, dem=dem)
    print(f"wrote {OUT / 'static.npz'}: lat {latlon[:, 0].min():.2f}..{latlon[:, 0].max():.2f}, lon "
          f"{latlon[:, 1].min():.2f}..{latlon[:, 1].max():.2f}, elevation p1/p50/p99 "
          f"{np.percentile(dem, [1, 50, 99]).round(1)} m, zero-elevation pixels {(dem == 0).mean():.4f}", flush=True)


def patch_grid(c):
    """Lon/lat of the 10 x 10 ERA5 grid (row 0 = north, 10.24 km spacing) centred on the patch, in Lambert-93."""
    from scripts.build_era5land import GRID, STEP_KM
    xc, yc = c[:, 0].mean(), c[:, 1].mean()
    off = (np.arange(GRID) - (GRID - 1) / 2) * STEP_KM * 1000
    X, Y = np.meshgrid(xc + off, yc - off)
    return Transformer.from_crs(L93, 4326, always_xy=True).transform(X, Y)


def _one(args):
    from scripts.build_era5land import sample
    return sample(*args)


def era(start: str, workers: int):
    from scripts.build_era5land import DAY0, HIST, ROOT, _init, load_daily_full
    t0 = time.time()
    daily, lat, lon = load_daily_full()
    print(f"daily drivers {daily.shape} loaded in {(time.time() - t0) / 60:.1f} min", flush=True)
    d0 = (dt.date.fromisoformat(start) - DAY0).days - HIST
    ps = patches()
    jobs = [(*patch_grid(c), d0) for _, _, c in ps]
    with Pool(workers, initializer=_init, initargs=(daily, lat, lon)) as pool:
        arr = np.stack(pool.map(_one, jobs, chunksize=16))
    out = ROOT / "full"
    np.save(out / f"pastis_{start}.npy", arr)
    np.save(out / f"pastis_{start}_names.npy", np.array([p[0] for p in ps]))
    print(f"pastis {start}: {arr.shape}, NaN fraction {np.isnan(arr).mean():.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--static", action="store_true")
    ap.add_argument("--era", nargs="*", default=[], help="window start dates YYYY-MM-DD")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if a.static:
        static(a.workers)
    for s in a.era:
        era(s, a.workers)


if __name__ == "__main__":
    main()
