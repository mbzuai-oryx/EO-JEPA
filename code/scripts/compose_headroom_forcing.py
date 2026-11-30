"""Per-window driver routing with FORCING features (2026-10-21, follow-up of compose_headroom.py).

compose_headroom.py showed a large oracle headroom for per-window routing but a gate on the model's own forecasts
captured none of it. Here the gate sees what should physically decide whether a window is weather-driven: the
ERA5-Land forcing of the window (era5land/full/<bench>_windows.npy, (240 days, 15 channels, 10 x 10), days 0-89
antecedent, 90-139 context, 140-239 target; standardised with the EarthNet2021 ERA5-Land statistics), summarised per
channel as the spatial mean over the target period, over the context + antecedent period, and their difference
(within-window anomaly), plus the target-period max of t2m / VPD and min of top-layer soil water.
Seasonal pairs: both windows' features and their difference (the year-to-year weather contrast of the pair).
Optionally concatenated with the model-forecast features (--with_model_feats). Same routing set, folds, metrics and
CIs as compose_headroom.py. Output: results/experiments/compose/<name>_headroom_forcing.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import GradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compose_headroom as H  # noqa: E402
import compose_search as C  # noqa: E402

ERA = Path("/nfs-stor/diaa.abuhani/eojepa/era5land/full")
CH = ["t2m_mean", "t2m_min", "t2m_max", "vpd_mean", "vpd_max", "ssrd", "tp", "evap", "sp", "wind", "swe",
      "sm1", "sm2", "sm3", "sm4"]


def window_forcing(bench):
    a = np.load(ERA / f"{bench}_windows.npy", mmap_mode="r")
    names = list(np.load(ERA / f"{bench}_windows_names.npy"))
    st = np.load(ERA / "stats.npz")
    mu, sd = st["mean"].astype(np.float32), st["std"].astype(np.float32)
    uids = C.G["uids"]
    pos = {n: i for i, n in enumerate(names)}
    rows = []
    for u in uids:
        x = (np.asarray(a[pos[u]], np.float32).mean((-1, -2)) - mu) / sd          # (240, 15) spatial mean
        tgt, ctx = np.nanmean(x[140:], 0), np.nanmean(x[:140], 0)
        ext = [np.nanmax(x[140:, CH.index("t2m_max")]), np.nanmax(x[140:, CH.index("vpd_max")]),
               np.nanmin(x[140:, CH.index("sm1")]), np.nansum(x[140:, CH.index("tp")])]
        rows.append(np.concatenate([tgt, ctx, tgt - ctx, ext]))
    F = np.nan_to_num(np.stack(rows).astype(np.float32))
    if bench == "extreme":
        return F
    idx = {u: i for i, u in enumerate(uids)}
    pairs = pd.read_csv(C.CSVS["seasonal"])
    return np.stack([np.concatenate([F[idx[p.window_uid_a]], F[idx[p.window_uid_b]],
                                     F[idx[p.window_uid_a]] - F[idx[p.window_uid_b]]]) for p in pairs.itertuples()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="compose_hybrid_frozen")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--with_model_feats", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    res = {}
    for bench in ("extreme", "seasonal"):
        C.load(a.name, bench)
        combos = [(x, y) for x in C.GRID for y in C.GRID]
        cands = C.BASE + combos
        R = C.all_rows(cands, a.workers)
        F = window_forcing(bench)
        if a.with_model_feats:
            F = np.concatenate([F, H.all_feats(a.workers)], 1)
        fold = C.folds()
        allsel = np.ones(len(fold), bool)
        ref = C.metrics(R["forecast"], allsel)
        O = np.stack([H.unit_obj(R[c], ref) for c in cands], 1)
        O = np.where(np.isfinite(O), O, np.nanmax(O[np.isfinite(O)]))
        ri = [cands.index(c) for c in H.ROUTE]
        best_small = O[:, ri].argmin(1)
        _, oof_s = C.crossfit(R, C.BASE, fold)
        _, oof_c = C.crossfit(R, combos, fold)
        pick = np.zeros(len(fold), int)
        acc = []
        for f in (0, 1):
            tr_, te = fold != f, fold == f
            clf = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=0)
            clf.fit(F[tr_], best_small[tr_])
            pick[te] = clf.predict(F[te])
            acc.append(float((pick[te] == best_small[te]).mean()))
        oof_g = H.assemble(R, pick, H.ROUTE)
        r = {"best_single_crossfit": C.metrics(oof_s, allsel), "best_weighting_crossfit": C.metrics(oof_c, allsel),
             "oracle_small": C.metrics(H.assemble(R, best_small, H.ROUTE), allsel),
             "gate_forcing_crossfit": C.metrics(oof_g, allsel), "gate_label_accuracy": acc,
             "majority_label_rate": float(np.bincount(best_small).max() / len(best_small)),
             "ci95_gate_minus_best_single": C.boot(oof_g, oof_s), "ci95_gate_minus_best_weighting": C.boot(oof_g, oof_c)}
        res[bench] = r
        for k in ("best_single_crossfit", "best_weighting_crossfit", "oracle_small", "gate_forcing_crossfit"):
            print(bench, f"{k:<24}", {m: round(float(v), 4) for m, v in r[k].items()}, flush=True)
        print(bench, "label accuracy", acc, "majority", round(r["majority_label_rate"], 3), flush=True)
        print(bench, "CI gate - best single", r["ci95_gate_minus_best_single"], flush=True)
        print(bench, "CI gate - best weighting", r["ci95_gate_minus_best_weighting"], flush=True)
    tag = "_with_model" if a.with_model_feats else ""
    out = Path(__file__).resolve().parents[2] / "results/experiments/compose"
    (out / f"{a.name}_headroom_forcing{tag}.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
