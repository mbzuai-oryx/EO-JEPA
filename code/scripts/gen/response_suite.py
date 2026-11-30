"""Weather-response suite on GreenEarthNet's natural experiments (B5): the same location and season in different years.

Pairs: test cubes sharing a location (lat / lon in the file name) and season (MAM / MJJ / JAS / SON) but different years
(ood-t: 2021 vs 2022 at the val locations; ood-s 2017-2019 + ood-st 2021-2022 at the same OOD locations). For each pair
and land-cover class (forest, shrub, grass, crop, all four), on the mean-NDVI trajectories over clear pixels of the
class (frames where both years have observations), with the EO-WM definitions (eval/eowm_seasonal_metrics.py):
  DRR  mean |pred_a - pred_b| / mean |gt_a - gt_b| over steps with |gt diff| > 0.02      (ideal 1)
  DHR  sign agreement of (pred_a - pred_b) and (gt_a - gt_b) over steps with |gt diff| > 0.02
  PDC  Spearman, across pairs, of total |pred diff| vs total |gt diff|
plus AC = Pearson correlation of predicted vs observed year-to-year differences over all (pair, step).
Pairs are also split by the difference in ERA5 top-layer soil water over the forecast window (terciles; the driest
tercile = the year with the drier soil is much drier), from gen/weather/<split>_daily.npy.
Sources: our predictions (.npz from eval_v2_gen.py: ensemble mean, no-weather, oracle read-out) or a baseline's
NetCDF predictions (--nc_dir; series computed here with the official mask). 1,000-pair bootstrap 95 % CIs.
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

GEN = Path("/nfs-stor/diaa.abuhani/eojepa/data/greenearthnet")
WEATHER = Path("/nfs-stor/diaa.abuhani/eojepa/gen/weather")          # --weather picks gen/weather_era5land
CLASSES = ["forest", "shrub", "grass", "crop", "all", "cube"]          # cube = every clear pixel
LC = [10, 20, 30, 40]
THR = 0.02
SM1 = 12                     # daily field index of top-layer soil water: swvl1 in ERA5 FIELDS, sm1 in fields.json
GROUPS = {"ood-t": ["ood-t_chopped"], "ood-s": ["ood-s_chopped", "ood-st_chopped"]}


def key(rel: str):
    season, name = rel.split("/")[-2], Path(rel).stem
    lat, lon = re.findall(r"(-?\d+\.\d+)", name)[-2:]
    return (season[:3], lat, lon), 2000 + int(season[3:5])


def series_from_nc(pred_nc: Path, targ_nc: Path):
    import xarray as xr
    t, p = xr.open_dataset(targ_nc), xr.open_dataset(pred_nc)
    tt = t.isel(time=slice(4, None, 5)).isel(time=slice(10, None))
    m = ((tt.s2_dlmask < 1) & tt.s2_SCL.isin([1, 2, 4, 5, 6, 7])).values
    nd = ((tt.s2_B8A - tt.s2_B04) / (tt.s2_B8A + tt.s2_B04 + 1e-8)).clip(-1, 1).values
    pr = p.ndvi_pred.clip(-1, 1).fillna(0.5).values
    lc = t.esawc_lc.values
    cls = [lc == c for c in LC] + [np.isin(lc, LC), np.ones_like(lc, bool)]
    S = lambda x: np.stack([np.nansum(np.where(m & c, x, 0), (1, 2)) / np.maximum((m & c).sum((1, 2)), 1) for c in cls])
    return S(pr), S(nd), np.stack([(m & c).sum((1, 2)) for c in cls])


def load(split, src, nc_dir):
    """{rel: dict(pred=(5, 20), true=(5, 20), n=(5, 20), [noweather, oracle])}."""
    out = {}
    if nc_dir:
        for f in sorted((Path(nc_dir) / split).rglob("*.nc")):
            rel = str(f.relative_to(Path(nc_dir) / split))
            p, t, n = series_from_nc(f, GEN / split / rel)
            out[rel] = {"pred": p, "true": t, "n": n}
    else:
        for f in sorted((Path(src) / split).rglob("*.npz")):
            z = np.load(f)
            rel = str(f.relative_to(Path(src) / split).with_suffix(".nc"))
            out[rel] = {"pred": z["series"].mean(0), "noweather": z["series_noweather"].mean(0),
                        "oracle": z["series_oracle"], "true": z["series_true"], "n": z["series_n"],
                        "member0": z["series"][0]}
    return out


def soil_water(split):
    global SM1
    fj = WEATHER / "fields.json"
    if fj.exists():
        SM1 = json.loads(fj.read_text())["fields"].index("sm1")
    names = json.loads((WEATHER / f"{split}_names.json").read_text())
    d = np.load(WEATHER / f"{split}_daily.npy", mmap_mode="r")
    sw = np.nanmean(np.asarray(d[:, 90 + 50:, SM1]), 1)                     # forecast window (cube days 50..149)
    return dict(zip(names, sw))


def pair_metrics(a, b, k, c):
    ok = (a["n"][c] > 0) & (b["n"][c] > 0)
    gd = (a["true"][c] - b["true"][c])[ok]
    pd_ = (a[k][c] - b[k][c])[ok]
    if gd.size == 0:
        return None
    v = np.abs(gd) > THR
    drr = np.abs(pd_[v]).mean() / np.abs(gd[v]).mean() if v.any() else np.nan
    return {"drr": drr, "hits": int((np.sign(gd[v]) == np.sign(pd_[v])).sum()), "nv": int(v.sum()),
            "tot_g": np.abs(gd).sum(), "tot_p": np.abs(pd_).sum(), "gd": gd, "pd": pd_}


def summarize(recs):
    if len(recs) < 3:
        return None
    drr = np.nanmean([r["drr"] for r in recs])
    dhr = sum(r["hits"] for r in recs) / max(sum(r["nv"] for r in recs), 1)
    pdc = stats.spearmanr([r["tot_g"] for r in recs], [r["tot_p"] for r in recs])[0]
    g, p = np.concatenate([r["gd"] for r in recs]), np.concatenate([r["pd"] for r in recs])
    ac = stats.pearsonr(g, p)[0] if g.size > 2 else np.nan
    return {"DRR": drr, "DHR": dhr, "PDC": pdc, "AC": ac, "pairs": len(recs)}


def boot(recs, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = defaultdict(list)
    for _ in range(n):
        s = summarize([recs[i] for i in rng.integers(0, len(recs), len(recs))])
        if s:
            for k in ("DRR", "DHR", "PDC", "AC"):
                vals[k].append(s[k])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in vals.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/nfs-stor/diaa.abuhani/eojepa/preds/v2_gen")
    ap.add_argument("--nc_dir", default="", help="baseline NetCDF predictions instead of our .npz")
    ap.add_argument("--name", default="v2_gen")
    ap.add_argument("--out", default="/home/diaa.abuhani/eojepa/results/experiments/response")
    ap.add_argument("--weather", default="weather", help="gen/<dir> for the soil-water split")
    a = ap.parse_args()
    global WEATHER
    WEATHER = WEATHER.parent / a.weather
    res = {}
    for group, splits in GROUPS.items():
        cubes, sw = {}, {}
        for s in splits:
            for rel, v in load(s, a.src, a.nc_dir).items():
                k, yr = key(rel)
                cubes.setdefault(k, {})[yr] = v
                sw[(k, yr)] = soil_water(s).get(rel, np.nan) if (WEATHER / f"{s}_names.json").exists() else np.nan
        kinds = ["pred"] + ([] if a.nc_dir else ["noweather", "oracle", "member0"])
        pairs = [(k, y1, y2) for k, yrs in cubes.items() for y1, y2 in itertools.combinations(sorted(yrs), 2)]
        dsw = np.array([abs(sw[(k, y1)] - sw[(k, y2)]) for k, y1, y2 in pairs])
        terc = np.nanpercentile(dsw, [33.3, 66.7]) if np.isfinite(dsw).any() else [np.nan, np.nan]
        for kind in kinds:
            for c, cname in enumerate(CLASSES):
                recs = {"all_pairs": [], "large_soil_water_diff": []}
                for (k, y1, y2), d in zip(pairs, dsw):
                    r = pair_metrics(cubes[k][y1], cubes[k][y2], kind, c)
                    if r is None:
                        continue
                    recs["all_pairs"].append(r)
                    if np.isfinite(d) and d >= terc[1]:
                        recs["large_soil_water_diff"].append(r)
                for subset, rr in recs.items():
                    s = summarize(rr)
                    if s:
                        s["ci95"] = boot(rr)
                        res[f"{group}/{kind}/{cname}/{subset}"] = s
        print(f"{group}: {len(cubes)} locations, {len(pairs)} pairs", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"{a.name}.json").write_text(json.dumps(res, indent=1, default=float))
    for k, v in res.items():
        if k.endswith("all_pairs"):
            print(k, {m: round(v[m], 3) for m in ("DRR", "DHR", "PDC", "AC")}, "pairs", v["pairs"])


if __name__ == "__main__":
    main()
