"""Idea 2 (2026-10-21): level from the land context, dynamics from the forcing, on the saved v1-hybrid forecasts.

Per pixel and band, over the 20 target frames:
  lvlT_dynW   = mean_t(T) + (W - mean_t(W))     Tessera-only level, weather-only temporal shape
  lvlJ_dynW   = mean_t(J) + (W - mean_t(W))     joint level, weather-only shape
  lvlT_dynWJ  = mean_t(T) + (J - mean_t(J))     Tessera-only level, joint shape
with W = weather only (no_tessera), T = Tessera only (no_weather), J = joint (forecast); clipped to [0, 1].
No free parameters: compared directly with the single sources and with the cross-fitted best single source
(compose_search), paired 95 % bootstrap CIs. Output: results/experiments/compose/<name>_decomp.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compose_search as C  # noqa: E402

DECOMP = {"lvlT_dynW": ("no_weather", "no_tessera"), "lvlJ_dynW": ("forecast", "no_tessera"),
          "lvlT_dynWJ": ("no_weather", "forecast")}
_pred = C.pred


def pred(i, cand):
    if isinstance(cand, str) and cand in DECOMP:
        lv, dy = (_pred(i, k) for k in DECOMP[cand])                   # (4, T, H, W)
        return (lv.mean(1, keepdim=True) + dy - dy.mean(1, keepdim=True)).clamp(0, 1)
    return _pred(i, cand)


C.pred = pred                                                          # workers fork after this


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="compose_hybrid_frozen")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    torch.set_num_threads(1)
    res = {}
    for bench in ("extreme", "seasonal"):
        C.load(a.name, bench)
        cands = C.BASE + list(DECOMP)
        R = C.all_rows(cands, a.workers)
        fold = C.folds()
        allsel = np.ones(len(fold), bool)
        _, oof_s = C.crossfit(R, C.BASE, fold)
        r = {c: C.metrics(R[c], allsel) for c in cands}
        r["best_single_crossfit"] = C.metrics(oof_s, allsel)
        for d in DECOMP:
            r[f"ci95_{d}_minus_best_single"] = C.boot(R[d], oof_s)
            r[f"ci95_{d}_minus_weather_only"] = C.boot(R[d], R["no_tessera"])
            r[f"ci95_{d}_minus_tessera_only"] = C.boot(R[d], R["no_weather"])
        res[bench] = r
        for k in cands + ["best_single_crossfit"]:
            print(bench, f"{k:<22}", {m: round(float(v), 4) for m, v in r[k].items()}, flush=True)
        for d in DECOMP:
            print(bench, d, "- best single", r[f"ci95_{d}_minus_best_single"], flush=True)
    out = Path(__file__).resolve().parents[2] / "results/experiments/compose"
    (out / f"{a.name}_decomp.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
