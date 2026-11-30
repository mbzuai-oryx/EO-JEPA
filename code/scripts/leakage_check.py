"""Train/test leakage audit: footprints + dates + perceptual hashes (pHash) for every cube we train or test on.

  leakage_check.py index  --out <dir> [--workers N]      per-cube records (parallel; reads every cube once)
  leakage_check.py compare --out <dir>                   overlap / near-duplicate report -> <dir>/report.json

Per cube: dataset, split, tile, pixel window (EN21), approximate centre lat/lon, the date window the model may see in
training (train cubes: the whole cube) or must forecast (test cubes: the target frames), and 32 x 32 block-mean
thumbnails of the terrain (DEM, date-independent) and of the cloud-free luminance composite (train: all frames;
test: target frames), each with a 64-bit DCT perceptual hash (pHash: top-left 8 x 8 DCT coefficients > their median).
Training data audited: EN21 train (stage 1, world model, EO-VAE fine-tune, aligned decoder) and GreenEarthNet train
(fine-tune). Test data: EN21 IID / OOD / Extreme / Seasonal tracks (the EO-WM benchmarks are windows of the last two),
GreenEarthNet val / OOD-t / OOD-s / OOD-st.
Checks (compare): (1) exact pixel-window intersection for EN21 cubes in the same MGRS tile; (2) cross-tile and
cross-dataset candidates by centre distance; (3) for every test cube, the minimum pHash Hamming distance to any train
cube (terrain and imagery) against the distance between unrelated cubes; (4) candidates are verified by the Pearson
correlation of the 32 x 32 terrain thumbnails (same ground: r ~ 1). Leakage = same ground AND the training cube's
dates overlap the test cube's target period.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.fft import dctn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.cubes import TILE_PX, cube_latlon, parse_name  # noqa: E402

D = Path("/nfs-stor/diaa.abuhani/eojepa/data")
EN21_SPLITS = {"train": None, "iid_test_split": 10, "ood_test_split": 10, "extreme_test_split": 20,
               "seasonal_test_split": 70}                                  # number of context frames
GEN_SPLITS = ["train", "val_chopped", "ood-t_chopped", "ood-s_chopped", "ood-st_chopped"]


def thumb(a):
    """(128, 128) -> (32, 32) block mean, NaNs filled with the image median."""
    a = np.asarray(a, np.float32)
    a = np.where(np.isfinite(a), a, np.nanmedian(a) if np.isfinite(a).any() else 0.0)
    return a.reshape(32, 4, 32, 4).mean((1, 3))


def phash(t):
    c = dctn(t, norm="ortho")[:8, :8].ravel()
    return np.packbits(c > np.median(c[1:]))                               # 8 bytes


def composite(lum, ok):
    """lum (H, W, T) luminance, ok (H, W, T) clear -> per-pixel median over clear frames."""
    x = np.where(ok, lum, np.nan)
    with np.errstate(all="ignore"):
        return np.nanmedian(x, -1)


def en21_record(args):
    split, path = args
    p = Path(path)
    m = parse_name(str(p))
    parts = p.stem.split("_")
    if split != "train":
        parts = parts[1:]                                                  # context_<tile>_...
    start, end = dt.date.fromisoformat(parts[1]), dt.date.fromisoformat(parts[2])
    r0, r1, c0, c1 = (int(x) for x in parts[3:7])
    z = np.load(p)
    dem = z["highresstatic"][..., 0].astype(np.float32) * 4000 - 2000            # metres
    if split == "train":
        h = z["highresdynamic"]
        bad = (h[:, :, 6, :] >= 0.5) | np.isnan(h[:, :, :4, :]).any(2)
        lum, ok = h[:, :, :3, :].astype(np.float32).mean(2), ~bad
        t0, t1 = start, end
    else:
        tp = p.parent.parent.parent / "target" / p.parent.name / p.name.replace("context_", "target_", 1)
        h = np.load(tp)["highresdynamic"]
        ok = ~((h[:, :, 4, :] >= 0.5) | np.isnan(h[:, :, :4, :]).any(2))
        lum = h[:, :, :3, :].astype(np.float32).mean(2)
        t0, t1 = start + dt.timedelta(days=5 * EN21_SPLITS[split]), end
    lat, lon = cube_latlon(str(p))
    td, ti = thumb(dem), thumb(composite(lum, ok))
    return {"ds": "en21", "split": split, "id": p.name, "tile": m["tile"], "win": (r0, r1, c0, c1), "lat": lat,
            "lon": lon, "t0": t0.isoformat(), "t1": t1.isoformat(), "dem": td, "img": ti,
            "h_dem": phash(td), "h_img": phash(ti)}


def gen_record(args):
    import xarray as xr
    split, path = args
    p = Path(path)
    ds = xr.open_dataset(p)
    times = ds.time.values.astype("datetime64[D]").astype(object)
    ok = ((ds.s2_dlmask < 1) & ds.s2_SCL.isin([1, 2, 4, 5, 6, 7])).transpose("lat", "lon", "time").values
    lum = ((ds.s2_B02 + ds.s2_B03 + ds.s2_B04) / 3).transpose("lat", "lon", "time").values
    last = times[-1]
    sel = np.ones(len(times), bool) if split == "train" else np.array([(last - t).days < 100 for t in times])
    dem = ds.cop_dem.transpose("lat", "lon").values if "cop_dem" in ds else np.zeros((128, 128))
    td, ti = thumb(dem), thumb(composite(lum[..., sel], ok[..., sel]))
    t0, t1 = times[sel][0], times[sel][-1]
    rec = {"ds": "gen", "split": split, "id": f"{p.parent.name}/{p.name}", "tile": p.name.split("_")[2]
           if p.name.startswith("minicube") else "", "win": None, "lat": float(ds.lat.mean()),
           "lon": float(ds.lon.mean()), "t0": str(t0), "t1": str(t1), "dem": td, "img": ti,
           "h_dem": phash(td), "h_img": phash(ti)}
    ds.close()
    return rec


def safe(fn):
    def run(a):
        try:
            return fn(a)
        except Exception as e:                                          # noqa: BLE001
            return {"error": f"{a[1]}: {e!r}"}
    return run


def _en21(a):
    return safe(en21_record)(a)


def _gen(a):
    return safe(gen_record)(a)


def index(out: Path, workers: int, limit: int):
    jobs = []
    for s in EN21_SPLITS:
        sub = D / "earthnet2021" / s / ("" if s == "train" else "context")
        fs = sorted(sub.glob("*/*.npz"))
        jobs += [("en21", s, str(f)) for f in (fs[:: max(1, len(fs) // limit)][:limit] if limit else fs)]
    for s in GEN_SPLITS:
        fs = sorted((D / "greenearthnet" / s).glob("**/*.nc"))
        jobs += [("gen", s, str(f)) for f in (fs[:: max(1, len(fs) // limit)][:limit] if limit else fs)]
    print(f"indexing {len(jobs)} cubes", flush=True)
    recs, errs = [], []
    with ProcessPoolExecutor(workers) as pool:
        for k, r in enumerate(pool.map(_dispatch, jobs, chunksize=8)):
            (errs if "error" in r else recs).append(r if "error" not in r else r["error"])
            if k % 5000 == 0:
                print(f"  {k}/{len(jobs)}", flush=True)
    meta = [{k: v for k, v in r.items() if k not in ("dem", "img", "h_dem", "h_img")} for r in recs]
    np.savez_compressed(out / "index.npz", dem=np.stack([r["dem"] for r in recs]).astype(np.float32),
                        img=np.stack([r["img"] for r in recs]).astype(np.float32),
                        h_dem=np.stack([r["h_dem"] for r in recs]), h_img=np.stack([r["h_img"] for r in recs]))
    json.dump({"meta": meta, "errors": errs}, open(out / "index.json", "w"), default=str)
    print(f"indexed {len(recs)} cubes, {len(errs)} errors -> {out}", flush=True)


def _dispatch(job):
    ds, s, f = job
    return _en21((s, f)) if ds == "en21" else _gen((s, f))


POP = np.array([bin(i).count("1") for i in range(256)], np.uint8)


def hamming(a, B):
    """a (8,) uint8, B (N, 8) uint8 -> (N,) Hamming distances."""
    return POP[np.bitwise_xor(B, a)].sum(1)


def corr(a, B):
    a = (a - a.mean()) / (a.std() + 1e-6)
    B = (B - B.mean((1, 2), keepdims=True)) / (B.std((1, 2), keepdims=True) + 1e-6)
    return (B * a).mean((1, 2))


def overlap_days(r, q):
    a0, a1 = max(r["t0"][:10], q["t0"][:10]), min(r["t1"][:10], q["t1"][:10])
    return max(0, (dt.date.fromisoformat(a1) - dt.date.fromisoformat(a0)).days + 1) if a0 <= a1 else 0


def compare(out: Path):
    with np.load(out / "index.npz") as f:                                # into memory once: NpzFile re-reads per access
        z = {k: f[k] for k in f.files}
    meta = json.load(open(out / "index.json"))["meta"]
    tr = {ds: [i for i, m in enumerate(meta) if m["ds"] == ds and m["split"] == "train"] for ds in ("en21", "gen")}
    tests = sorted({(m["ds"], m["split"]) for m in meta if m["split"] != "train"})
    lat, lon = np.array([m["lat"] for m in meta]), np.array([m["lon"] for m in meta])
    km = lambda i, J: np.hypot((lat[J] - lat[i]) * 111.0, (lon[J] - lon[i]) * 111.0 * np.cos(np.radians(lat[i])))
    rng = np.random.default_rng(0)
    by_tile = {}
    for j in tr["en21"]:
        by_tile.setdefault(meta[j]["tile"], []).append(j)
    relief = z["dem"].max((1, 2)) - z["dem"].min((1, 2))
    report = {}
    # trained-on data per test set: EN21 tests only see EN21 train; GreenEarthNet tests see both (pre-train + fine-tune)
    for ds, split in tests:
        T = [i for i, m in enumerate(meta) if m["ds"] == ds and m["split"] == split]
        S = np.array(tr["en21"] + (tr["gen"] if ds == "gen" else []))
        same_ground, leak, cand, min_dem, min_img = [], [], 0, [], []
        for i in T:
            hd, hi = hamming(z["h_dem"][i], z["h_dem"][S]), hamming(z["h_img"][i], z["h_img"][S])
            min_dem.append(int(hd.min())); min_img.append(int(hi.min()))
            near = S[(km(i, S) < 4.0) | (hd <= 4)]                       # spatial candidates or near-duplicate terrain
            if meta[i]["ds"] == "en21":
                w = meta[i]["win"]                                      # exact same-tile pixel-window intersection
                for j in by_tile.get(meta[i]["tile"], []):
                    v = meta[j]["win"]
                    ov = max(0, min(w[1], v[1]) - max(w[0], v[0])) * max(0, min(w[3], v[3]) - max(w[2], v[2]))
                    if ov > 0:
                        near = np.append(near, j)
            near = np.unique(near)
            cand += len(near)
            if len(near):
                r, ri = corr(z["dem"][i], z["dem"][near]), corr(z["img"][i], z["img"][near])
                for j, rj, rij in zip(near, r, ri):
                    # same ground: terrain matches (needs > 5 m relief to be informative) or, on flat terrain,
                    # the imagery matches at a nearby centre
                    flat = relief[i] < 5 or relief[j] < 5
                    if (not flat and rj > 0.95) or (flat and rij > 0.97 and km(i, np.array([j]))[0] < 4.0):
                        od = overlap_days(meta[j], meta[i])
                        same_ground.append((meta[i]["id"], meta[j]["split"], meta[j]["id"], float(rj), od))
                        if od > 0:
                            leak.append(same_ground[-1])
        # null: Hamming distance between random unrelated pairs (different tiles)
        null_d, null_i = [], []
        for _ in range(2000):
            a, b = rng.integers(len(meta), size=2)
            if meta[a]["tile"] != meta[b]["tile"] and abs(lat[a] - lat[b]) > 0.5:
                null_d.append(int(hamming(z["h_dem"][a], z["h_dem"][b][None])[0]))
                null_i.append(int(hamming(z["h_img"][a], z["h_img"][b][None])[0]))
        q = lambda x: {p: float(np.percentile(x, p)) for p in (0.1, 1, 5, 50)}
        test_ids = {sg[0] for sg in same_ground}
        leak_ids = {lk[0] for lk in leak}
        report[f"{ds}/{split}"] = {
            "n_test": len(T), "n_train_compared": int(len(S)), "candidate_pairs_checked": int(cand),
            "test_cubes_same_ground_as_train": len(test_ids), "frac_same_ground": len(test_ids) / max(len(T), 1),
            "test_cubes_target_period_seen_in_train": len(leak_ids), "frac_leak": len(leak_ids) / max(len(T), 1),
            "min_hamming_dem": q(min_dem), "min_hamming_img": q(min_img),
            "null_hamming_dem": q(null_d), "null_hamming_img": q(null_i),
            "leak_ids": sorted(leak_ids), "same_ground_ids": sorted(test_ids),
            "examples_leak": leak[:10], "examples_same_ground_other_dates": [s for s in same_ground if s[4] == 0][:5]}
        print(f"{ds}/{split}: {len(T)} test cubes | same ground as a train cube: {len(test_ids)} "
              f"({100 * len(test_ids) / max(len(T), 1):.2f}%) | target period seen in training: {len(leak_ids)} "
              f"({100 * len(leak_ids) / max(len(T), 1):.2f}%) | min pHash dist img p1 {q(min_img)[1]:.0f} "
              f"(null p1 {q(null_i)[1]:.0f})", flush=True)
    # positive control: EN21 train cubes with the identical pixel window at different dates are the same ground;
    # the detector must flag them (terrain r > 0.95 on informative relief, small pHash distance)
    groups = {}
    for j in tr["en21"]:
        groups.setdefault((meta[j]["tile"], tuple(meta[j]["win"])), []).append(j)
    pairs = [(g[0], g[1]) for g in groups.values() if len(g) > 1]
    if pairs:
        a, b = np.array(pairs).T
        r = np.array([corr(z["dem"][i], z["dem"][[j]])[0] for i, j in zip(a, b)])
        informative = (relief[a] >= 5) & (relief[b] >= 5)
        hd = np.array([hamming(z["h_dem"][i], z["h_dem"][[j]])[0] for i, j in zip(a, b)])
        hi = np.array([hamming(z["h_img"][i], z["h_img"][[j]])[0] for i, j in zip(a, b)])
        report["positive_control"] = {
            "same_window_pairs": len(pairs), "informative_relief": int(informative.sum()),
            "detected_terrain_r>0.95": float((r[informative] > 0.95).mean()) if informative.any() else None,
            "hamming_dem_median": float(np.median(hd)), "hamming_img_median": float(np.median(hi))}
        print("positive control:", report["positive_control"], flush=True)
    json.dump(report, open(out / "report.json", "w"), indent=1, default=str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["index", "compare"])
    ap.add_argument("--out", default="/nfs-stor/diaa.abuhani/eojepa/leakage")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="debug: cubes per split (stride-sampled)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    index(out, a.workers, a.limit) if a.cmd == "index" else compare(out)


if __name__ == "__main__":
    main()
