"""Per-window driver routing: is there headroom beyond one weighting per task? (2026-10-21, go/no-go)

Uses the saved v1-hybrid forecasts of scripts/compose_search.py (eval_hybrid.py --mode compose) and the same
candidates (joint / weather only / Tessera only / neither, and the 7 x 7 composition grid).
  oracle_all    per window (Extreme) / per pair (Seasonal) the candidate with the best per-unit objective, in
                hindsight: the upper bound of any routing
  oracle_small  the same restricted to the routing set ROUTE (what the gate chooses from)
  gate          a classifier picks the ROUTE member per unit from forecast-time features only (the model's own
                forecasts, no targets): predicted drop and level of the weather-only / Tessera-only / neither
                forecasts, and the size of the weather and Tessera effects; trained on one tile fold, applied to
                the other (cross-fitting, as compose_search)
  rule          1-D threshold on the weather-only predicted drop: weather-heavy above, Tessera-heavy below
Compared with the cross-fitted best single source and best single weighting (compose_search), with paired 95 % CIs.
Per-unit objective: Extreme mean of NDVI MAE, trough NDVI MAE, drop error, each relative to the joint model's
benchmark value; Seasonal mean of NDVI MAE (relative), |DRR - 1| and 1 - DHR of the pair.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import GradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compose_search as C  # noqa: E402

ROUTE = ["no_tessera", "no_weather", "forecast", (0.75, 0.25), (0.75, 0.5), (1.0, 0.25), (0.5, 0.5)]


def traj(x):
    """(4, T, H, W) reflectance [B, G, R, NIR] -> mean NDVI per frame over pixels (T,)."""
    nd = (x[3] - x[2]) / (x[3] + x[2] + 1e-8)
    return nd.mean((-1, -2))


def feats(i):
    x = {k: np.asarray(C.G["x"][k][i], np.float32) for k in C.BASE}
    tr = {k: traj(v) for k, v in x.items()}
    f = []
    for k in ("no_tessera", "no_weather", "nocond", "forecast"):
        t = tr[k]
        f += [t[0] - t.min(), t.mean(), t.min()]
    f += [np.abs(tr["no_tessera"] - tr["nocond"]).mean(), np.abs(tr["no_weather"] - tr["nocond"]).mean(),
          np.abs(tr["no_tessera"] - tr["no_weather"]).mean()]
    return np.array(f, np.float32)


def all_feats(workers):
    n = len(C.G["uids"])
    with ProcessPoolExecutor(workers, initializer=C.load, initargs=(C.G["name"], C.G["bench"], None)) as ex:
        F = np.stack(list(ex.map(feats, range(n), chunksize=16)))
    if C.G["bench"] == "extreme":
        return F
    uid_idx = {w["uid"]: i for i, w in enumerate(C.G["wins"][:n])}
    pairs = pd.read_csv(C.CSVS["seasonal"])
    out = []
    for p in pairs.itertuples():
        a, b = F[uid_idx[p.window_uid_a]], F[uid_idx[p.window_uid_b]]
        out.append(np.concatenate([a, b, a - b]))
    return np.stack(out)


def unit_obj(r, ref):
    """Per window / pair objective (lower is better) from compose_search rows; ref = joint benchmark metrics."""
    if C.G["bench"] == "extreme":
        nd = r[:, 0] / np.maximum(r[:, 1], 1)
        tr = np.where(r[:, 3] > 0, r[:, 2] / np.maximum(r[:, 3], 1), np.nan)
        terms = [nd / ref["ndvi_mae"], tr / ref["trough_ndvi_mae"], r[:, 4] / ref["drop_amplitude_error"]]
    else:
        nd = np.nanmean(r[:, 5:7], 1) / ref["per_window_ndvi_mae"]
        dhr = np.where(r[:, 2] > 0, r[:, 1] / np.maximum(r[:, 2], 1), np.nan)
        terms = [nd, np.abs(r[:, 0] - 1), 1 - dhr]
    return np.nanmean(np.stack(terms), 0)


def assemble(R, choice, cands):
    out = np.zeros_like(R[cands[0]])
    for j, c in enumerate(cands):
        out[choice == j] = R[c][choice == j]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="compose_hybrid_frozen")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    torch.set_num_threads(1)
    res = {}
    for bench in ("extreme", "seasonal"):
        C.load(a.name, bench)
        combos = [(x, y) for x in C.GRID for y in C.GRID]
        cands = C.BASE + combos
        R = C.all_rows(cands, a.workers)
        F = all_feats(a.workers)
        fold = C.folds()
        allsel = np.ones(len(fold), bool)
        ref = C.metrics(R["forecast"], allsel)
        O = np.stack([unit_obj(R[c], ref) for c in cands], 1)           # (units, candidates)
        O = np.where(np.isfinite(O), O, np.nanmax(O[np.isfinite(O)]))
        r = {"joint": ref}
        _, oof_s = C.crossfit(R, C.BASE, fold)
        _, oof_c = C.crossfit(R, combos, fold)
        r["best_single_crossfit"] = C.metrics(oof_s, allsel)
        r["best_weighting_crossfit"] = C.metrics(oof_c, allsel)
        r["oracle_all"] = C.metrics(assemble(R, O.argmin(1), cands), allsel)
        ri = [cands.index(c) for c in ROUTE]
        Os = O[:, ri]
        best_small = Os.argmin(1)
        r["oracle_small"] = C.metrics(assemble(R, best_small, ROUTE), allsel)
        # gate: classifier on forecast-time features, cross-fitted by tile fold
        pick = np.zeros(len(fold), int)
        for f in (0, 1):
            tr_, te = fold != f, fold == f
            clf = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=0)
            ys = best_small[tr_]
            if len(set(ys)) == 1:
                pick[te] = ys[0]
                continue
            clf.fit(F[tr_], ys)
            pick[te] = clf.predict(F[te])
        oof_g = assemble(R, pick, ROUTE)
        r["gate_crossfit"] = C.metrics(oof_g, allsel)
        r["gate_choice_counts"] = {str(ROUTE[j]): int((pick == j).sum()) for j in range(len(ROUTE))}
        # rule: threshold on the weather-only predicted drop (feature 0), weather-only above, Tessera-only below
        pick_r = np.zeros(len(fold), int)
        drop = F[:, 0]
        for f in (0, 1):
            tr_, te = fold != f, fold == f
            best_t, best_o = None, np.inf
            for t in np.quantile(drop[tr_], np.linspace(0.05, 0.95, 19)):
                ch = np.where(drop[tr_] > t, ROUTE.index("no_tessera"), ROUTE.index("no_weather"))
                o = np.nanmean(Os[tr_][np.arange(tr_.sum()), ch])
                if o < best_o:
                    best_t, best_o = t, o
            pick_r[te] = np.where(drop[te] > best_t, ROUTE.index("no_tessera"), ROUTE.index("no_weather"))
        r["rule_crossfit"] = C.metrics(assemble(R, pick_r, ROUTE), allsel)
        r["ci95_gate_minus_best_single"] = C.boot(oof_g, oof_s)
        r["ci95_gate_minus_best_weighting"] = C.boot(oof_g, oof_c)
        res[bench] = r
        for k in ("joint", "best_single_crossfit", "best_weighting_crossfit", "oracle_small", "oracle_all", "gate_crossfit",
                  "rule_crossfit"):
            print(bench, f"{k:<24}", {m: round(float(v), 4) for m, v in r[k].items()}, flush=True)
        print(bench, "gate picks", r["gate_choice_counts"], flush=True)
        print(bench, "CI gate - best single", r["ci95_gate_minus_best_single"], flush=True)
        print(bench, "CI gate - best weighting", r["ci95_gate_minus_best_weighting"], flush=True)
    out = Path(__file__).resolve().parents[2] / "results/experiments/compose"
    (out / f"{a.name}_headroom.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
