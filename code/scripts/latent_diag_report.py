"""Table of the latent diagnostic (slurm/latent_diag.sbatch): oracle read-outs on frozen DOFA future tokens.

For each variant: the oracle decoder and the linear probe (both on the TRUE future tokens), on the EO-WM benchmarks
and EarthNet2021 IID/OOD ENS (after slurm/score_readout.sbatch readout_diag_<variant>), next to pixel persistence.
Reference: the oracle of the frozen-DOFA forecast model's read-out (readout_ac_meteo_dofa_res).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path("/nfs-stor/diaa.abuhani/eojepa")
VARIANTS = sys.argv[1:] or ["avg_last", "cw_last", "frame_last", "cw_ml", "frame_ml"]
COLS = ["Ext NDVI", "Ext trough", "Ext pix", "Ext DAE", "Sea NDVI", "Sea pix", "Sea DHR", "Sea PDC", "IID ENS", "OOD ENS"]


def row(name, method):
    def get(p, *k):
        try:
            d = json.load(open(p))
            for x in k:
                d = d[x]
            return d
        except Exception:
            return float("nan")
    e = ROOT / "eval" / f"readout_{name}" / "extreme_summer" / f"{method}.json"
    s = ROOT / "eval" / f"readout_{name}" / "seasonal_pairs" / f"{method}.json"
    p = ROOT / "preds" / f"readout_{name}"
    return [get(e, "overall", "ndvi_mae"), get(e, "overall", "trough_ndvi_mae"), get(e, "overall", "pixel_mae"),
            get(e, "overall", "drop_amplitude_error"), get(s, "overall", "per_window_ndvi_mae"),
            get(s, "overall", "per_window_pixel_mae"), get(s, "overall", "DHR"), get(s, "overall", "PDC_spearman"),
            get(p / "iid_test_split" / f"{method}_ens.json", "EarthNetScore"),
            get(p / "ood_test_split" / f"{method}_ens.json", "EarthNetScore")]


def main():
    print("| variant | head | " + " | ".join(COLS) + " |")
    print("|---|---|" + "---|" * len(COLS))
    rows = [("ref: ac_meteo_dofa (forecast model)", "ac_meteo_dofa_res", "oracle")]
    rows += [(v, f"diag_{v}", h) for v in VARIANTS for h in ("oracle", "probe")]
    rows += [("persistence", "ac_meteo_dofa_res", "persistence")]
    for label, name, head in rows:
        print(f"| {label} | {head} | " + " | ".join(f"{x:.4f}" for x in row(name, head)) + " |")


if __name__ == "__main__":
    main()
