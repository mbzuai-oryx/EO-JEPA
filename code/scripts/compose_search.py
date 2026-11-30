"""Compositional driver guidance on the v1 hybrid (2026-10-19, item 1).

The hybrid is trained with the weather action and the Tessera land context each dropped at random, so one checkpoint
gives four forecasts per window (eval_hybrid.py --mode compose, decoded reflectance):
  nocond (u), weather only (w = no_tessera), Tessera only (t = no_weather), joint (forecast).
Composition:  x(a, b) = u + a (w - u) + b (t - u),  clipped to [0, 1]; (1, 0) = weather only, (0, 1) = Tessera only,
(0, 0) = neither; the joint model is not a special case and is kept as its own candidate.

Selection is honest: windows are split into 2 folds by Sentinel-2 tile (all windows / pairs of a tile in one fold);
(a, b) is chosen on one fold and applied to the other (cross-fitting), so every reported number is out-of-fold. The
"best single source" baseline is selected the same way among {joint, weather only, Tessera only, neither}.
Objective per benchmark (lower is better) = mean relative change vs the joint model on the selection fold of
  Extreme Summer : NDVI MAE, trough NDVI MAE, drop-amplitude error
  Seasonal pairs : per-window NDVI MAE, |DRR - 1|, -DHR, -PDC
Metrics use the EO-WM reference code (eval/eowm_*_metrics.py) with its pixel-weighted aggregation, from per-window
sums and counts. 95 % CIs: 1000-sample paired bootstrap over windows (Extreme) / pairs (Seasonal).
Output: results/experiments/compose/<name>.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.eowm_extreme_metrics import ExtremeMetricAccumulator, parse_benchmark_meta  # noqa: E402
from eval.eowm_seasonal_metrics import PairMetricComputer, compute_window_summary  # noqa: E402
from eval.windows import CSV as CSVS, load_windows  # noqa: E402

ROOT = Path("/nfs-stor/diaa.abuhani/eojepa/eval")
BASE = ["forecast", "no_tessera", "no_weather", "nocond"]          # joint, weather only, Tessera only, neither
GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
G: dict = {}


def load(name, bench, cands=None):
    torch.set_num_threads(1)                         # one thread per worker process: no oversubscription
    d = ROOT / name / "compose" / bench
    G.update(name=name, bench=bench, cands=cands, x={k: np.load(d / f"{k}.npy", mmap_mode="r") for k in BASE},
             gt=np.load(d / "gt.npy", mmap_mode="r"), gv=np.load(d / "gt_valid.npy", mmap_mode="r"),
             wins=load_windows(bench), uids=json.load(open(d / "uids.json")))
    assert G["uids"] == [w["uid"] for w in G["wins"]][: len(G["uids"])]


def pred(i, cand):
    x = G["cache"] if G.get("cache_i") == i else {k: np.asarray(G["x"][k][i], np.float32) for k in BASE}
    if isinstance(cand, str):
        return torch.from_numpy(x[cand])
    a, b = cand
    u, w, t = (torch.from_numpy(x[k]) for k in ("nocond", "no_tessera", "no_weather"))
    return (u + a * (w - u) + b * (t - u)).clamp(0, 1)


def extreme_row(i, cand, gt, gv, meta):
    """(ndvi sum, ndvi count, trough sum, trough count, drop error or nan) of one window."""
    acc = ExtremeMetricAccumulator()
    acc.update_sample(pred(i, cand)[None], gt, gv, meta)
    dae = acc.sum_drop_amp_error if acc.drop_amp_count else math.nan
    return (acc.sum_ndvi_mae, acc.ndvi_pixel_count, acc.sum_trough_ndvi_mae, acc.trough_ndvi_count, dae)


def window(i):
    """Every candidate on window i, reading its arrays once: Extreme -> list of rows, Seasonal -> list of summaries."""
    for k in BASE:                                   # load this window's forecasts once into the per-process cache
        G.setdefault("cache", {})[k] = np.asarray(G["x"][k][i], np.float32)
    G["cache_i"] = i
    gt, gv = torch.from_numpy(np.asarray(G["gt"][i])), torch.from_numpy(np.asarray(G["gv"][i]))
    w = G["wins"][i]
    if G["bench"] == "extreme":
        meta = parse_benchmark_meta(w["meta"])
        return [extreme_row(i, c, gt, gv, meta) for c in G["cands"]]
    return [compute_window_summary(pred(i, c)[None], gt, gv, w["uid"])[0] for c in G["cands"]]


def all_rows(cands, workers):
    """{candidate: per-window rows (Extreme) / per-pair rows (Seasonal)}, one pass over the windows."""
    n = len(G["uids"])
    with ProcessPoolExecutor(workers, initializer=load, initargs=(G["name"], G["bench"], cands)) as ex:
        per_win = list(ex.map(window, range(n), chunksize=8))
    if G["bench"] == "extreme":
        return {c: np.array([per_win[i][j] for i in range(n)], np.float64) for j, c in enumerate(cands)}
    pairs = pd.read_csv(CSVS["seasonal"])
    keys = ("DRR", "dhr_hits", "dhr_valid_steps", "real_ndvi_div_total", "pred_ndvi_div_total", "ndvi_mae_a", "ndvi_mae_b")
    out = {}
    for j, c in enumerate(cands):
        summ = {G["wins"][i]["uid"]: per_win[i][j] for i in range(n)}
        _, rec = PairMetricComputer(CSVS["seasonal"], summ).compute_all()
        by = {r["pair_id"]: r for r in rec}
        out[c] = np.array([[by.get(str(p), {}).get(k, math.nan) for k in keys] for p in pairs.pair_id], np.float64)
    return out


def metrics(r, sel):
    r = r[sel]
    if G["bench"] == "extreme":
        return {"ndvi_mae": r[:, 0].sum() / max(r[:, 1].sum(), 1), "trough_ndvi_mae": r[:, 2].sum() / max(r[:, 3].sum(), 1),
                "drop_amplitude_error": np.nanmean(r[:, 4])}
    ok = np.isfinite(r[:, 3]) & np.isfinite(r[:, 4])
    pdc = stats.spearmanr(r[ok, 3], r[ok, 4])[0] if ok.sum() > 2 else math.nan
    nd = np.concatenate([r[:, 5], r[:, 6]])
    return {"per_window_ndvi_mae": np.nanmean(nd), "DRR_mean": np.nanmean(r[:, 0]),
            "DHR": np.nansum(r[:, 1]) / max(np.nansum(r[:, 2]), 1), "PDC_spearman": pdc}


def objective(m, ref):
    rel = lambda k, sign=1: sign * (m[k] - ref[k]) / max(abs(ref[k]), 1e-9)
    if G["bench"] == "extreme":
        return np.mean([rel("ndvi_mae"), rel("trough_ndvi_mae"), rel("drop_amplitude_error")])
    drr = (abs(m["DRR_mean"] - 1) - abs(ref["DRR_mean"] - 1)) / max(abs(ref["DRR_mean"] - 1), 1e-3)
    return np.mean([rel("per_window_ndvi_mae"), drr, rel("DHR", -1), rel("PDC_spearman", -1)])


def folds():
    """Fold (0/1) per window (Extreme) or per pair (Seasonal), by Sentinel-2 tile, deterministic."""
    if G["bench"] == "extreme":
        tiles = [w["cube"].split("_")[0] for w in G["wins"][: len(G["uids"])]]
    else:
        tiles = list(pd.read_csv(CSVS["seasonal"]).tile_id.astype(str))
    u = sorted(set(tiles))
    rng = np.random.default_rng(0)
    f = dict(zip(rng.permutation(u), itertools.cycle([0, 1])))
    return np.array([f[t] for t in tiles])


def crossfit(R, cands, fold):
    """Out-of-fold selection: per fold, the candidate with the best objective on the other fold.
    Returns (chosen candidate per fold, out-of-fold rows assembled from each fold's choice)."""
    chosen, out = {}, np.zeros_like(R["forecast"])
    for f in (0, 1):
        sel, ev = fold != f, fold == f
        ref = metrics(R["forecast"], sel)
        best = min(cands, key=lambda c: objective(metrics(R[c], sel), ref))
        chosen[f] = best
        out[ev] = R[best][ev]
    return chosen, out


def boot(ra, rb, n=1000, seed=0):
    """Paired bootstrap of metric(a) - metric(b): 95 % CI per metric."""
    rng = np.random.default_rng(seed)
    N = len(ra)
    d = {}
    for _ in range(n):
        s = rng.integers(0, N, N)
        ma, mb = metrics(ra, s), metrics(rb, s)
        for k in ma:
            d.setdefault(k, []).append(ma[k] - mb[k])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="compose_hybrid_frozen")
    ap.add_argument("--benches", nargs="+", default=["extreme", "seasonal"])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    res = {}
    for bench in a.benches:
        load(a.name, bench)
        combos = [(x, y) for x in GRID for y in GRID]
        cands = BASE + combos
        R = all_rows(cands, a.workers)
        fold = folds()
        allsel = np.ones(len(fold), bool)
        r = {"fixed": {str(c): metrics(R[c], allsel) for c in BASE}}
        ch_c, oof_c = crossfit(R, combos, fold)
        ch_s, oof_s = crossfit(R, BASE, fold)
        r["composed_crossfit"] = {"chosen": {f: list(c) for f, c in ch_c.items()}, **metrics(oof_c, allsel)}
        r["best_single_crossfit"] = {"chosen": ch_s, **metrics(oof_s, allsel)}
        r["ci95_composed_minus_best_single"] = boot(oof_c, oof_s)
        r["ci95_composed_minus_joint"] = boot(oof_c, R["forecast"])
        r["grid_full"] = {f"{c[0]},{c[1]}": metrics(R[c], allsel) for c in combos}     # in-sample, for the figure
        r["fold_sizes"] = [int((fold == 0).sum()), int((fold == 1).sum())]
        res[bench] = r
        print(bench, json.dumps({k: r[k] for k in ("composed_crossfit", "best_single_crossfit")}, default=float), flush=True)
        print(bench, "joint", json.dumps(r["fixed"]["forecast"], default=float), flush=True)
        print(bench, "CI composed - best single", json.dumps(r["ci95_composed_minus_best_single"]), flush=True)
    out = Path(__file__).resolve().parents[2] / "results/experiments/compose"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.name}.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
