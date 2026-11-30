"""Inputs of the v1 hybrid world model for GreenEarthNet cubes (GreenEarthNet-v1, user-approved 2026-10-21).

--era5land   (N, 240, 15, 10, 10) float16: 90 antecedent + 150 cube days of the 15 ERA5-Land channels of v1
             (scripts/build_era5land.py --set full), sampled bilinearly (land neighbours) on a 10 x 10 grid at
             10.24 km centred on the cube, in the cube's UTM zone. Normalised at load time with the *EarthNet2021*
             training statistics (stats.npz copied from era5land/full), as the pretrained v1 model expects.
--tessera    Tessera v1 previous-year embeddings pooled to the 16 x 16 token grid (scripts/extract_tessera.py logic,
             tiles streamed from Source Cooperative), 10 m sample points derived from the cube's own lat / lon
             coordinates (20 m pixel centres +- a quarter pixel). Year = start year - 1 (no leakage); 2016 has no
             v1 tiles, so 2017 cubes get valid = 0 (the model was trained with Tessera dropped, p = 0.15).
Cube order and names = gen/latents/<split>_meta.json (the EO-VAE tokens the hybrid also reads).
Output: /nfs-stor/diaa.abuhani/eojepa/gen_v1/{era5land/<split>.npy, <split>_names.npy, stats.npz;
        tessera/tessera_<split>_y-1.npz}
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, "/nfs-stor/diaa.abuhani/eojepa/pylib")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import h5py  # noqa: E402
from pyproj import Transformer  # noqa: E402

import scripts.build_era5land as BE  # noqa: E402
import scripts.extract_tessera as ET  # noqa: E402
from data.greenearthnet import GEN_ROOT, WORK  # noqa: E402

OUT = Path("/nfs-stor/diaa.abuhani/eojepa/gen_v1")
SPLITS = ["train", "val_chopped", "ood-t_chopped", "ood-s_chopped", "ood-st_chopped"]
GEO: dict = {}


def geo(rel: str):
    """1-D lat (north first) and lon of the cube's 128 pixel centres."""
    with h5py.File(GEN_ROOT / rel) as h:
        return np.asarray(h["lat"][()], np.float64), np.asarray(h["lon"][()], np.float64)


def lonlat_10m(rel: str):
    """(256, 256) lon / lat of the 10 m sample points, row 0 = north (for the Tessera pooling)."""
    lat, lon = GEO[rel]
    def half(v):
        d = np.diff(v).mean()
        return np.stack([v - d / 4, v + d / 4], 1).ravel()
    la, lo = half(lat), half(lon)
    if la[0] < la[-1]:
        la = la[::-1]
    LO, LA = np.meshgrid(lo, la)
    return LO, LA


def grid_10x10(lat_c: float, lon_c: float):
    zone = int((lon_c + 180) // 6) + 1
    tr = Transformer.from_crs(4326, 32600 + zone, always_xy=True)
    xc, yc = tr.transform(lon_c, lat_c)
    off = (np.arange(BE.GRID) - (BE.GRID - 1) / 2) * BE.STEP_KM * 1000
    X, Y = np.meshgrid(xc + off, yc - off)
    return tr.transform(X, Y, direction="INVERSE")


def era_one(args):
    lat_c, lon_c, start = args
    glon, glat = grid_10x10(lat_c, lon_c)
    return BE.sample(glon, glat, (dt.date.fromisoformat(start) - BE.DAY0).days - BE.HIST)


def build_era5land(splits, workers):
    out = OUT / "era5land"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(BE.ROOT) / "full" / "stats.npz", out / "stats.npz")      # EN21 training statistics
    t0 = time.time()
    daily, lat, lon = BE.load_daily_full()
    print(f"ERA5-Land daily {daily.shape} from {BE.DAY0}, {(time.time() - t0) / 60:.1f} min", flush=True)
    for split in splits:
        m = json.loads((WORK / "latents" / f"{split}_meta.json").read_text())
        jobs = list(zip(m["lat"], m["lon"], m["start"]))
        t0 = time.time()
        with Pool(workers, initializer=BE._init, initargs=(daily, lat, lon)) as pool:
            arr = np.stack(pool.map(era_one, jobs, chunksize=32))
        np.save(out / f"{split}.npy", arr)
        np.save(out / f"{split}_names.npy", np.array(m["name"]))
        print(f"{split}: {arr.shape}, NaN fraction {np.isnan(arr).mean():.4f}, {(time.time() - t0) / 60:.1f} min",
              flush=True)


def build_tessera(splits, workers):
    import pandas as pd
    out = OUT / "tessera"
    out.mkdir(parents=True, exist_ok=True)
    man = pd.read_parquet(Path(ET.OUT_DIR, "manifest_v1.parquet"), columns=["year", "lon_i", "lat_i"])
    have = set(zip(man.year.astype(int), man.lon_i.astype(int), man.lat_i.astype(int)))
    for split in splits:
        m = json.loads((WORK / "latents" / f"{split}_meta.json").read_text())
        names = m["name"]
        t0 = time.time()
        with Pool(workers) as pool:
            for rel, g in zip(names, pool.map(geo, names, chunksize=64)):
                GEO[rel] = g
        ET.cube_lonlat = lonlat_10m                          # process_tile looks it up at call time (fork)
        years = np.array([int(s[:4]) - 1 for s in m["start"]])
        jobs = defaultdict(list)
        for i, rel in enumerate(names):
            lo, la = lonlat_10m(rel)
            ki, kj = ET.tile_key(lo[::32, ::32].ravel().tolist() + [lo[-1, 0], lo[-1, -1], lo[0, -1]],
                                 la[::32, ::32].ravel().tolist() + [la[-1, 0], la[-1, -1], la[0, -1]])
            for t in set(zip(ki.tolist(), kj.tolist())):
                if (int(years[i]),) + t in have:
                    jobs[(int(years[i]),) + t].append((i, rel))
        jobs = [(y, li, la_, cs) for (y, li, la_), cs in sorted(jobs.items())]
        print(f"{split}: {len(names)} cubes, {len(jobs)} tile-years (geometry {(time.time() - t0) / 60:.1f} min)",
              flush=True)
        G, P = ET.GRID, ET.POOL
        sums = np.zeros((len(names), G, G, 128), np.float32)
        cnts = np.zeros((len(names), G, G), np.float32)
        t0, fails = time.time(), []
        with Pool(workers) as pool:
            for k, (res, err) in enumerate(pool.imap_unordered(ET.process_tile, jobs, chunksize=1)):
                if err:
                    fails.append(err)
                for ci, s, c in res:
                    sums[ci] += s; cnts[ci] += c
                if (k + 1) % 500 == 0 or k + 1 == len(jobs):
                    el = time.time() - t0
                    print(f"  {k + 1}/{len(jobs)} tiles, {el / 60:.1f} min, failed {len(fails)}", flush=True)
        emb = (sums / np.maximum(cnts, 1)[..., None]).astype(np.float16)
        valid = (cnts / P ** 2).astype(np.float16)
        f = out / f"tessera_{split}_y-1.npz"
        np.savez(f, names=np.array(names), emb=emb, valid=valid, year=years)
        cov = (valid.reshape(len(names), -1).mean(1) > 0.5).mean()
        print(f"{split}: wrote {f}, cubes > 50 % covered {cov:.3f}, failed tiles {len(fails)}", flush=True)
        for e in fails[:5]:
            print("  fail", e, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--era5land", action="store_true")
    ap.add_argument("--tessera", action="store_true")
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    if a.era5land:
        build_era5land(a.splits, a.workers)
    if a.tessera:
        build_tessera(a.splits, a.workers)


if __name__ == "__main__":
    main()
