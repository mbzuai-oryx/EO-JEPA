"""Tessera v1 embeddings for the 2433 PASTIS patches, pooled to the 16 x 16 token grid (CPU job).

Same tiles and per-pixel dequantisation as scripts/extract_tessera.py, but sampled at each PASTIS patch's own 128 x 128
10 m pixel centres (Lambert-93 footprint, scripts/build_pastis.pixel_xy) and pooled 8 x 8 per token (80 m). Year:
--year (default 2018, the year before the 2019 early-season window: no leakage of the forecast period).
Output: pastis/tessera_pastis_<year>.npz with ids, emb (N, 16, 16, 128) float16, valid (N, 16, 16) float16.
"""
from __future__ import annotations

import argparse
import io
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, "/nfs-stor/diaa.abuhani/eojepa/pylib")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402
from pyproj import Transformer  # noqa: E402

from scripts.build_pastis import L93, OUT, PX, patches, pixel_xy  # noqa: E402
from scripts.extract_tessera import OUT_DIR, TESSERA, fetch, fmt, tile_key  # noqa: E402

GRID = 16
POOL = PX // GRID
G = {}


def _init(lonlat):
    G["ll"] = lonlat


def process_tile(job):
    year, lon_i, lat_i, idxs = job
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
    for ci in idxs:
        lon, lat = G["ll"][ci]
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
    ap.add_argument("--year", type=int, default=2018)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    man = pd.read_parquet(Path(OUT_DIR, "manifest_v1.parquet"), columns=["year", "lon_i", "lat_i"])
    have = set(zip(man.year.astype(int), man.lon_i.astype(int), man.lat_i.astype(int)))
    ps = patches()
    to_ll = Transformer.from_crs(L93, 4326, always_xy=True)
    lonlat = []
    for _, _, c in ps:
        X, Y = pixel_xy(c)
        lon, lat = to_ll.transform(X, Y)
        lonlat.append((np.asarray(lon), np.asarray(lat)))
    jobs = defaultdict(list)
    for i, (lon, lat) in enumerate(lonlat):
        ki, kj = tile_key(lon, lat)
        for t in set(zip(ki.ravel().tolist(), kj.ravel().tolist())):
            if (a.year,) + t in have:
                jobs[(a.year,) + t].append(i)
    jobs = [(y, li, la, cs) for (y, li, la), cs in sorted(jobs.items())]
    print(f"{len(ps)} patches, {len(jobs)} tile-years", flush=True)
    sums = np.zeros((len(ps), GRID, GRID, 128), np.float32)
    cnts = np.zeros((len(ps), GRID, GRID), np.float32)
    t0, fails = time.time(), []
    with Pool(a.workers, initializer=_init, initargs=(lonlat,)) as pool:
        for k, (res, err) in enumerate(pool.imap_unordered(process_tile, jobs)):
            if err:
                fails.append(err)
            for ci, s, c in res:
                sums[ci] += s; cnts[ci] += c
            if (k + 1) % 50 == 0 or k + 1 == len(jobs):
                print(f"  {k + 1}/{len(jobs)} tiles, {(time.time() - t0) / 60:.1f} min, failed {len(fails)}", flush=True)
    emb = (sums / np.maximum(cnts, 1)[..., None]).astype(np.float16)
    valid = (cnts / POOL ** 2).astype(np.float16)
    f = OUT / f"tessera_pastis_{a.year}.npz"
    np.savez(f, ids=np.array([p[0] for p in ps]), emb=emb, valid=valid)
    print(f"wrote {f}: patches >50% covered {(valid.reshape(len(ps), -1).mean(1) > 0.5).mean():.3f}, failed {len(fails)}",
          flush=True)
    for e in fails[:10]:
        print("  fail", e, flush=True)


if __name__ == "__main__":
    main()
