"""Official EarthNetScore (EarthNet toolkit 0.3.11, parallel_score) for each prediction directory.

python scripts/score_ens.py --split iid_test_split --methods decoder persistence
Writes <preds>/<split>/<method>_ens.json (ENS, MAD, OLS, EMD, SSIM), <method>_data.json (the toolkit's
per-cube subscores and debug info) and <method>_horizon.json (per-frame reflectance MAE and raw SSIM,
averaged over cubes), and prints both tables. ENS subscores are defined over the whole 20-frame window,
so the horizon breakdown uses the toolkit's per-frame MAE and SSIM instead.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, "/nfs-stor/diaa.abuhani/eojepa/pylib")                      # scikit-image
# import parallel_score as a top-level module: the earthnet package __init__ imports pyproj, which
# scoring does not need (and a named module keeps it picklable for the worker pool)
sys.path.insert(0, "/home/diaa.abuhani/geojepa/_diag/en/earthnet-0.3.11/earthnet")
import parallel_score  # noqa: E402
from parallel_score import EarthNetScore  # noqa: E402

# The leaderboard was scored with scikit-image < 0.19, where structural_similarity on float images defaulted
# to data_range = 2 (the float dtype range -1..1). Newer versions require it explicitly; pass the old value
# so SSIM (and ENS) match the published numbers.
_ssim = parallel_score.metrics.structural_similarity


class _Metrics:
    @staticmethod
    def structural_similarity(a, b, **kw):
        kw.setdefault("data_range", 2.0)
        return _ssim(a, b, **kw)


parallel_score.metrics = _Metrics

ROOT = "/nfs-stor/diaa.abuhani/eojepa/data/earthnet2021"
N_FRAMES = 20


def horizon(data: dict) -> dict:
    """Per-frame means over cubes. Frames the toolkit skipped (too cloudy for SSIM: 1000; no valid pixel: NaN)
    are left out of that frame's mean."""
    n = len(next(iter(data.values()))[0]["debug_info"]["MAD"]["frames"])          # 20, or 40 / 140 (long tracks)
    acc = {"mae": [[] for _ in range(n)], "ssim": [[] for _ in range(n)]}
    for samples in data.values():
        d = samples[0]["debug_info"]
        # MAD frames: one per time step. SSIM frames: one per (time step, band), time-major.
        for key, src in (("mae", d["MAD"]["frames"]), ("ssim", d["SSIM"]["frames"])):
            per = len(src) // n
            for i, v in enumerate(src):
                if v is not None and math.isfinite(v) and v < 1000:
                    acc[key][i // per].append(v)
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    return {"day": [5 * (t + 1) for t in range(n)],
            "mae": [mean(x) for x in acc["mae"]], "ssim": [mean(x) for x in acc["ssim"]],
            "n_mae": [len(x) for x in acc["mae"]], "n_ssim": [len(x) for x in acc["ssim"]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="iid_test_split")
    ap.add_argument("--preds", default="/nfs-stor/diaa.abuhani/eojepa/preds")
    ap.add_argument("--methods", nargs="+", default=["probe", "decoder", "oracle", "persistence"])
    ap.add_argument("--workers", type=int, default=-1)
    a = ap.parse_args()
    rows, hz = {}, {}
    for m in a.methods:
        pdir = Path(a.preds, a.split, m)
        out = Path(a.preds, a.split, f"{m}_ens.json")
        data_f = Path(a.preds, a.split, f"{m}_data.json")
        EarthNetScore.get_ENS(str(pdir), f"{ROOT}/{a.split}", n_workers=a.workers, ens_output_file=str(out),
                              data_output_file=str(data_f))
        rows[m] = json.load(open(out))
        hz[m] = horizon(json.load(open(data_f)))
        json.dump(hz[m], open(Path(a.preds, a.split, f"{m}_horizon.json"), "w"))
        print(m, rows[m], flush=True)
    print(f"\n{a.split}")
    print(f"{'method':<12}" + "".join(f"{k:>8}" for k in ("ENS", "MAD", "OLS", "EMD", "SSIM")))
    for m, r in rows.items():
        print(f"{m:<12}" + "".join(f"{r.get(k, float('nan')):>8.4f}" for k in ("EarthNetScore", "Value (MAD)", "Trend (OLS)", "Distribution (EMD)", "Perceptual (SSIM)")))
    for key, name in (("mae", "reflectance MAE"), ("ssim", "raw SSIM")):
        print(f"\n{a.split} per-frame {name} (day after the last context frame)")
        print(f"{'day':>5}" + "".join(f"{m:>13}" for m in hz))
        for t in range(len(next(iter(hz.values()))[key])):
            print(f"{5 * (t + 1):>5}" + "".join(f"{hz[m][key][t]:>13.4f}" for m in hz))


if __name__ == "__main__":
    main()
