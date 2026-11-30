"""Tessera v1 embeddings for every EarthNet2021 cube, pooled to the 16 x 16 token grid (CPU job).

Tiles (0.1 deg, 10 m, 128-d int8 + per-pixel float32 scale, north-up UTM rasters whose georeferencing is in
the per-tile landmask GeoTIFF) are streamed from Source Cooperative and never stored. For each cube, the
256 x 256 10 m sample points of its footprint (EN21 MGRS pixel grid, geolocated like the EarthNet toolkit's
get_coords_from_cube) are read from every tile they fall in and mean-pooled per 16 x 16 block (160 m, one
encoder token).

Year: start year + --year_offset (default -1, the calendar year BEFORE the cube starts). Tessera's annual
embedding of the cube's own year is computed from that year's Sentinel-1/2 series, which overlaps the
forecast target, so offset 0 leaks the future. Cubes starting in 2017 have no 2016 tiles: valid = 0.

Output: <out>/tessera_<split>_y<offset>.npz with names, emb (N, 16, 16, 128) float16, valid (N, 16, 16)
float16 (fraction of valid 10 m pixels per token), year (N,).
"""
from __future__ import annotations

import argparse
import io
import math
import sys
import time
import urllib.request
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, "/nfs-stor/diaa.abuhani/eojepa/pylib")                 # pyproj, tifffile, pyarrow
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402
from pyproj import Transformer  # noqa: E402

from data.cubes import EN21_ROOT, _coords, cube_name, list_cubes, parse_name  # noqa: E402

TESSERA = "https://data.source.coop/tessera/tessera"
OUT_DIR = "/nfs-stor/diaa.abuhani/eojepa/tessera"
EXTREME_TILES = {"32UMC", "32UNC", "32UPC", "32UQC"}   # toolkit: these tiles' hr rows are offset by 57
N_SAMPLE, GRID = 256, 16                                # 10 m samples per side, tokens per side
POOL = N_SAMPLE // GRID


def cube_lonlat(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Lon/lat of the 256 x 256 10 m sample centres of a cube (row 0 = north), as in the EarthNet toolkit."""
    parts = Path(cube_name(path)).stem.split("_")
    tile, (hx0, hx1, hy0, hy1) = parts[0], map(int, parts[3:7])
    c = _coords()[tile]
    tr = Transformer.from_crs(c["EPSG"], 4326, always_xy=True)
    tx0, ty1 = tr.transform(c["MinLon"], c["MaxLat"], direction="INVERSE")
    if tile in EXTREME_TILES:
        hx0 += 57
    off = (np.arange(N_SAMPLE) + 0.5) * 10.0
    x = tx0 + 20.0 * hy0 + off                          # columns: easting
    y = ty1 - 20.0 * hx0 - off                          # rows: northing, north first
    X, Y = np.meshgrid(x, y)
    lon, lat = tr.transform(X, Y)
    return np.asarray(lon), np.asarray(lat)


def tile_key(lon, lat):
    """Tessera tile index (lon_i, lat_i) = centre * 100, tiles centred at .05 offsets."""
    return (np.floor(np.asarray(lon) * 10).astype(np.int64) * 10 + 5,
            np.floor(np.asarray(lat) * 10).astype(np.int64) * 10 + 5)


def fetch(url: str, tries: int = 5) -> bytes:
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "eojepa-extract/1.0 (geotessera-compatible)"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


def fmt(v: int) -> str:
    return f"{v / 100:.2f}"


def process_tile(job):
    """job = (year, lon_i, lat_i, [(cube_idx, path)]). Returns [(cube_idx, sums (16,16,128), counts (16,16))]."""
    year, lon_i, lat_i, cubes = job
    g = f"grid_{fmt(lon_i)}_{fmt(lat_i)}"
    try:
        emb = np.load(io.BytesIO(fetch(f"{TESSERA}/npy/v1/{year}/{g}/{g}.npy")))
        scl = np.load(io.BytesIO(fetch(f"{TESSERA}/npy/v1/{year}/{g}/{g}_scales.npy")))
        with tifffile.TiffFile(io.BytesIO(fetch(f"{TESSERA}/landmasks/v1/{g}.tiff"))) as t:
            p = t.pages[0]
            sx, sy = p.tags["ModelPixelScaleTag"].value[:2]
            x0, y0 = p.tags["ModelTiepointTag"].value[3:5]
            epsg = t.geotiff_metadata["ProjectedCSTypeGeoKey"]
            epsg = int(epsg.value if hasattr(epsg, "value") else epsg)
    except Exception as e:
        return [], f"{year}/{g}: {e}"
    H, W = scl.shape
    to_utm = Transformer.from_crs(4326, epsg, always_xy=True)
    out = []
    for ci, path in cubes:
        lon, lat = cube_lonlat(path)
        ki, kj = tile_key(lon, lat)
        inside = (ki == lon_i) & (kj == lat_i)
        if not inside.any():
            continue
        X, Y = to_utm.transform(lon[inside], lat[inside])
        c = np.floor((np.asarray(X) - x0) / sx).astype(np.int64)
        r = np.floor((y0 - np.asarray(Y)) / sy).astype(np.int64)
        ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
        rr, cc = np.nonzero(inside)
        rr, cc, r, c = rr[ok], cc[ok], r[ok], c[ok]
        s = scl[r, c]
        good = np.isfinite(s) & (s > 0)
        rr, cc, r, c, s = rr[good], cc[good], r[good], c[good], s[good]
        v = emb[r, c].astype(np.float32) * s[:, None]
        cell = (rr // POOL) * GRID + cc // POOL
        sums = np.zeros((GRID * GRID, emb.shape[-1]), np.float32)
        np.add.at(sums, cell, v)
        cnt = np.bincount(cell, minlength=GRID * GRID).astype(np.float32)
        out.append((ci, sums.reshape(GRID, GRID, -1), cnt.reshape(GRID, GRID)))
    return out, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "iid_test_split", "ood_test_split"])
    ap.add_argument("--year_offset", type=int, default=-1)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--every", type=int, default=1, help="debug: every n-th cube")
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--windows", nargs="*", default=[], help="EO-WM benchmark windows instead of splits "
                    "(seasonal extreme extreme_long seasonal_long): year = window start year + year_offset (long tracks: the "
                    "first chunk's start); keyed by window uid")
    a = ap.parse_args()
    man = pd.read_parquet(Path(OUT_DIR, "manifest_v1.parquet"), columns=["year", "lon_i", "lat_i"])
    have = set(zip(man.year.astype(int), man.lon_i.astype(int), man.lat_i.astype(int)))

    targets = [(s, None) for s in a.splits]
    if a.windows:
        from eval.windows import load_windows, window_path
        targets = [(f"{b}_windows", load_windows(b)) for b in a.windows]
    for split, wins in targets:
        if wins is None:
            paths = list_cubes(split, EN21_ROOT)[:: a.every][: a.limit or None]
        else:                                  # window-named paths carry each window's own start date
            wins = wins[: a.limit or None]
            paths = [window_path(w, w.get("tessera_start")) for w in wins]   # long tracks: one year per cube
        years = np.array([parse_name(p)["start"].year + a.year_offset for p in paths])
        jobs = defaultdict(list)
        t0 = time.time()
        for i, p in enumerate(paths):
            lon, lat = cube_lonlat(p)
            ki, kj = tile_key(lon[::32, ::32].ravel().tolist() + lon[-1, [0, -1]].tolist() + lon[0, [-1]].tolist(),
                              lat[::32, ::32].ravel().tolist() + lat[-1, [0, -1]].tolist() + lat[0, [-1]].tolist())
            for t in set(zip(ki.tolist(), kj.tolist())):
                if (int(years[i]),) + t in have:
                    jobs[(int(years[i]),) + t].append((i, p))
        jobs = [(y, li, la, cs) for (y, li, la), cs in sorted(jobs.items())]
        print(f"{split}: {len(paths)} cubes, {len(jobs)} tile-years to stream (planned in {time.time()-t0:.0f}s)",
              flush=True)

        sums = np.zeros((len(paths), GRID, GRID, 128), np.float32)
        cnts = np.zeros((len(paths), GRID, GRID), np.float32)
        t0, fails = time.time(), []
        with Pool(a.workers) as pool:
            for k, (res, err) in enumerate(pool.imap_unordered(process_tile, jobs, chunksize=1)):
                if err:
                    fails.append(err)
                for ci, s, c in res:
                    sums[ci] += s; cnts[ci] += c
                if (k + 1) % 200 == 0 or k + 1 == len(jobs):
                    el = time.time() - t0
                    print(f"  {k+1}/{len(jobs)} tiles, {el/60:.1f} min, eta {el/(k+1)*(len(jobs)-k-1)/60:.0f} min, "
                          f"failed {len(fails)}", flush=True)
        emb = (sums / np.maximum(cnts, 1)[..., None]).astype(np.float16)
        valid = (cnts / POOL ** 2).astype(np.float16)
        names = np.array([Path(p).stem for p in paths] if wins is None else [w["uid"] for w in wins])
        f = Path(a.out, f"tessera_{split}_y{a.year_offset:+d}.npz")
        np.savez(f, names=names, emb=emb, valid=valid, year=years)
        cov = (valid.reshape(len(paths), -1).mean(1) > 0.5).mean()
        print(f"{split}: wrote {f}  cubes >50% covered: {cov:.3f}  failed tiles: {len(fails)}", flush=True)
        for e in fails[:10]:
            print("  fail", e, flush=True)


if __name__ == "__main__":
    main()
