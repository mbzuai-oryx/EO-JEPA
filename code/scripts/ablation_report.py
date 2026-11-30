"""Downstream input-ablation table for the hybrid world model, with paired bootstrap confidence intervals.

Every method (eval_hybrid.py) forecasts the same windows / cubes, so each ablation is compared with the full model
sample by sample: delta = metric(ablation) - metric(full), 95% percentile interval over B bootstrap resamples of the
samples (windows, pairs or cubes). Metrics:
  Extreme Summer (1440 windows): NDVI MAE, pixel MAE, trough NDVI MAE, drop-amplitude error (DAE)
  Seasonal pairs (422 pairs):    NDVI MAE, DHR (pooled hits / steps), PDC (Spearman over pairs), |DRR - 1|
  EarthNet2021 IID / OOD:        ENS = harmonic mean of the mean MAD, OLS, EMD, SSIM over cubes (as the toolkit)
A difference whose interval excludes 0 is marked *; the sign column says whether removing the input hurts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path("/nfs-stor/diaa.abuhani/eojepa")
METHODS = ["forecast", "no_weather", "no_tessera", "no_date", "no_dem", "nocond", "persistence", "vae_oracle"]
LOWER = {"ndvi_mae", "pixel_mae", "trough_ndvi_mae", "drop_amplitude_error", "sea_ndvi_mae", "sea_drr_err"}


OFFICIAL = {}                                  # (method, metric) -> official benchmark number (pixel-pooled)


def extreme(name):
    out = {}
    for m in METHODS:
        f = ROOT / "eval" / name / "extreme_summer" / f"{m}.json"
        if f.exists():
            d = json.load(open(f))
            out[m] = {r["sample_id"]: r for r in d["per_sample"]}
            for k in ("ndvi_mae", "pixel_mae", "trough_ndvi_mae", "drop_amplitude_error"):
                OFFICIAL[(m, k)] = d["overall"].get(k, np.nan)
    ids = sorted(set.intersection(*(set(r) for r in out.values())))
    arr = {m: {k: np.array([float(out[m][i].get(k, np.nan)) for i in ids], dtype=float)
               for k in ("ndvi_mae", "pixel_mae", "trough_ndvi_mae", "drop_amplitude_error")} for m in out}
    stats = {k: (lambda a, idx, k=k: np.nanmean(a[k][idx])) for k in ("ndvi_mae", "pixel_mae", "trough_ndvi_mae",
                                                                       "drop_amplitude_error")}
    return arr, stats, len(ids)


def seasonal(name):
    out = {}
    for m in METHODS:
        f = ROOT / "eval" / name / "seasonal_pairs" / f"{m}.json"
        if f.exists():
            d = json.load(open(f))
            out[m] = {r["pair_id"]: r for r in d["per_pair"]}
            o = d["overall"]
            OFFICIAL.update({(m, "sea_ndvi_mae"): o.get("per_window_ndvi_mae", np.nan), (m, "sea_dhr"): o.get("DHR"),
                             (m, "sea_pdc"): o.get("PDC_spearman"), (m, "sea_drr_err"): abs(o.get("DRR_mean", np.nan) - 1)})
    ids = sorted(set.intersection(*(set(r) for r in out.values())))
    g = lambda m, k: np.array([float(out[m][i].get(k, np.nan)) for i in ids], dtype=float)
    arr = {m: {"ndvi": (g(m, "ndvi_mae_a") + g(m, "ndvi_mae_b")) / 2, "hits": g(m, "dhr_hits"),
               "steps": g(m, "dhr_valid_steps"), "real": g(m, "real_ndvi_div_total"),
               "pred": g(m, "pred_ndvi_div_total"), "drr": g(m, "DRR")} for m in out}

    def pdc(a, idx):
        ok = np.isfinite(a["real"][idx]) & np.isfinite(a["pred"][idx])
        return spearmanr(a["real"][idx][ok], a["pred"][idx][ok]).correlation
    stats = {"sea_ndvi_mae": lambda a, idx: np.nanmean(a["ndvi"][idx]),
             "sea_dhr": lambda a, idx: np.nansum(a["hits"][idx]) / max(np.nansum(a["steps"][idx]), 1),
             "sea_pdc": pdc,
             "sea_drr_err": lambda a, idx: abs(np.nanmean(a["drr"][idx]) - 1)}
    return arr, stats, len(ids)


def ens(name, split):
    out = {}
    for m in METHODS:
        f = ROOT / "preds" / name / split / f"{m}_data.json"
        if f.exists():
            d = json.load(open(f))
            out[m] = {k: v[0] for k, v in d.items()}
    if not out:
        return {}, {}, 0
    ids = sorted(set.intersection(*(set(r) for r in out.values())))
    arr = {m: {c: np.array([float(out[m][i][c]) if out[m][i][c] not in (None, "None") else np.nan for i in ids])
               for c in ("MAD", "OLS", "EMD", "SSIM")} for m in out}

    def score(a, idx):
        means = [np.nanmean(a[c][idx]) for c in ("MAD", "OLS", "EMD", "SSIM")]
        return len(means) / sum(1 / x for x in means)
    return arr, {f"ens_{split[:3]}": score}, len(ids)


def report(name, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    rows, cols = {}, []
    for arr, stats, n in (extreme(name), seasonal(name), ens(name, "iid_test_split"), ens(name, "ood_test_split")):
        if not arr or "forecast" not in arr:
            continue
        boot = [rng.integers(0, n, n) for _ in range(B)]
        full = np.arange(n)
        for k, fn in stats.items():
            cols.append(k)
            ref = fn(arr["forecast"], full)
            ref_b = np.array([fn(arr["forecast"], b) for b in boot])
            for m in arr:
                v_s = fn(arr[m], full)
                v = OFFICIAL.get((m, k), v_s)          # official number shown; delta / CI on the paired samples
                if m == "forecast":
                    rows.setdefault(m, {})[k] = (v, None)
                    continue
                d = np.array([fn(arr[m], b) for b in boot]) - ref_b
                lo, hi = np.nanpercentile(d, [2.5, 97.5])
                rows.setdefault(m, {})[k] = (v, (v_s - ref, lo, hi))
    return rows, cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="readout_hybrid_frozen")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    rows, cols = report(a.name, a.boot)
    print(f"# {a.name}: official value, and delta vs the full model over paired samples (per-window / per-pair /"
          f" per-cube means) [95% bootstrap CI]; * = CI excludes 0")
    print("| method | " + " | ".join(cols) + " |")
    print("|---|" + "---|" * len(cols))
    for m in METHODS:
        if m not in rows:
            continue
        cells = []
        for k in cols:
            v, d = rows[m].get(k, (np.nan, None))
            if d is None:
                cells.append(f"{v:.4f}")
            else:
                dv, lo, hi = d
                sig = "*" if lo > 0 or hi < 0 else ""
                worse = (dv > 0) == (k in LOWER)
                cells.append(f"{v:.4f} ({dv:+.4f} [{lo:+.4f}, {hi:+.4f}]{sig}{' worse' if sig and worse else ' better' if sig else ''})")
        print(f"| {m} | " + " | ".join(cells) + " |")
    json.dump({m: {k: list(map(float, [v] + (list(d) if d else []))) for k, (v, d) in r.items()} for m, r in rows.items()},
              open(ROOT / "eval" / a.name / "ablation_report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
