"""Out-of-fold choice of the weather-guidance weight for chunks >= 1 of the long-horizon rollout (eval_long.py --guide).

EN21 has no held-out sequences longer than 150 days (1 of 493 validation cubes has a consecutive cube), so the weight
is chosen by grouped cross-fitting on the test track: folds are groups of MGRS tiles; for each fold the weight with
the best ENS on the other folds is applied to that fold's cubes. ENS on a cube set = harmonic mean of the mean MAD,
OLS, EMD, SSIM sub-scores (as the EarthNet toolkit), from scripts/score_ens.py's <method>_data.json. The reported
out-of-fold ENS never uses a weight chosen on the cubes it is computed on. 95% CI of the difference to the full
model (w = 1) from a paired bootstrap over cubes.

python scripts/crossfit_long.py --split extreme_test_split
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

PREDS = "/nfs-stor/diaa.abuhani/eojepa/preds/hybrid_frozen_long"
KEYS = ("MAD", "OLS", "EMD", "SSIM")


def load(split, method, preds):
    d = json.load(open(Path(preds, split, f"{method}_data.json")))
    return {k: [np.nan if v[0][s] is None else float(v[0][s]) for s in KEYS] for k, v in d.items()}


def ens(rows: np.ndarray) -> float:
    """rows (n, 4) sub-scores -> ENS (toolkit: harmonic mean of nan-means, capped at 1)."""
    m = np.nanmean(rows, 0)
    m = m[np.isfinite(m)]
    return float(min(1.0, len(m) / np.sum(1.0 / (m + 1e-8)))) if len(m) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="extreme_test_split")
    ap.add_argument("--preds", default=PREDS)
    ap.add_argument("--weights", nargs="+", default=["0.00", "0.25", "0.50", "0.75"])
    ap.add_argument("--folds", type=int, default=5, help="max number of tile groups (fewer if fewer tiles)")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    cands = {f"guide{w}": f"guide{w}" for w in a.weights} | {"guide1.00": "forecast"}
    sc = {name: load(a.split, m, a.preds) for name, m in cands.items()}
    ref = {m: load(a.split, m, a.preds) for m in ("no_weather", "persistence")
           if Path(a.preds, a.split, f"{m}_data.json").exists()}
    cubes = sorted(set.intersection(*[set(v) for v in sc.values()]))
    tiles = sorted({c.split("_")[0] for c in cubes})
    k = min(a.folds, len(tiles))
    fold_of_tile = {t: i % k for i, t in enumerate(tiles)}
    fold = np.array([fold_of_tile[c.split("_")[0]] for c in cubes])
    X = {n: np.array([sc[n][c] for c in cubes]) for n in sc}               # (n_cubes, 4) per candidate

    chosen = np.empty(len(cubes), dtype=object)
    picks = {}
    for f in range(k):
        tr = fold != f
        best = max(X, key=lambda n: ens(X[n][tr]))
        picks[f] = (best, [t for t in tiles if fold_of_tile[t] == f])
        chosen[fold == f] = best
    oof = np.stack([X[chosen[i]][i] for i in range(len(cubes))])
    full = X["guide1.00"]

    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(a.boot):
        idx = rng.integers(0, len(cubes), len(cubes))
        diffs.append(ens(oof[idx]) - ens(full[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])

    res = {"split": a.split, "n_cubes": len(cubes), "folds": k,
           "picks": {f"fold{f}": {"weight": p[0], "tiles": p[1]} for f, p in picks.items()},
           "ens_in_sample": {n: ens(X[n]) for n in X},
           "ens_out_of_fold": ens(oof), "ens_full_model": ens(full),
           "diff_oof_minus_full": ens(oof) - ens(full), "diff_ci95": [float(lo), float(hi)],
           "reference": {m: ens(np.array([ref[m][c] for c in cubes if c in ref[m]])) for m in ref}}
    out = Path(a.preds, a.split, "guidance_crossfit.json")
    json.dump(res, open(out, "w"), indent=1)
    print(f"{a.split}: {len(cubes)} cubes, {len(tiles)} tiles, {k} folds")
    print("in-sample ENS per weight (all cubes; not a result, for orientation):")
    for n, v in sorted(res["ens_in_sample"].items()):
        print(f"  {n:<10} {v:.4f}")
    for f, p in picks.items():
        print(f"  fold {f}: chose {p[0]} on the other folds (held-out tiles {', '.join(p[1])})")
    print(f"out-of-fold ENS {res['ens_out_of_fold']:.4f} vs full model {res['ens_full_model']:.4f}: "
          f"diff {res['diff_oof_minus_full']:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    for m, v in res["reference"].items():
        print(f"  reference {m:<12} {v:.4f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
