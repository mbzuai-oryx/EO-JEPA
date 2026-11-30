"""Collect ENS (IID/OOD) and EO-WM benchmark results of the residual read-outs into one table (markdown).
Reads preds/readout_<name>/<split>/<method>_ens.json and eval/readout_<name>/{seasonal_pairs,extreme_summer}/<method>.json."""
import json
from pathlib import Path

ROOT = Path("/nfs-stor/diaa.abuhani/eojepa")
MODELS = [("stage2_res", "EO-JEPA (joint, hand-made weather)"),
          ("ac_weather_res", "EO-JEPA-AC, hand-made weather"),
          ("ac_meteo_res", "EO-JEPA-AC, learned meteo (E-OBS)"),
          ("ac_era5l_res", "EO-JEPA-AC, learned meteo (E-OBS + ERA5-Land)"),
          ("ac_meteo_dofa_res", "EO-JEPA-AC, learned meteo (E-OBS), DOFA encoder"),
          ("ac_meteo_dofa_mae_res", "EO-JEPA-AC, learned meteo (E-OBS), DOFA encoder + EN21 MAE adaptation"),
          ("ac_meteo_tessera_dofa_res", "EO-JEPA-AC, learned meteo + Tessera land context, DOFA encoder"),
          ("ac_era5_dofa_ema_res", "EO-JEPA-AC model A: ERA5-only meteorology, DOFA + EMA fine-tuning")]


def get(p, *keys):
    try:
        d = json.load(open(p))
        for k in keys:
            d = d[k]
        return float(d)
    except Exception:
        return float("nan")


def row(name, method):
    r = ROOT / "preds" / f"readout_{name}"
    s = ROOT / "eval" / f"readout_{name}" / "seasonal_pairs" / f"{method}.json"
    e = ROOT / "eval" / f"readout_{name}" / "extreme_summer" / f"{method}.json"
    return [get(r / "iid_test_split" / f"{method}_ens.json", "EarthNetScore"),
            get(r / "ood_test_split" / f"{method}_ens.json", "EarthNetScore"),
            get(r / "iid_test_split" / f"{method}_ens.json", "Perceptual (SSIM)"),
            get(s, "overall", "per_window_pixel_mae"), get(s, "overall", "per_window_ndvi_mae"),
            get(s, "overall", "DRR_mean"), get(s, "overall", "DHR"), get(s, "overall", "PDC_spearman"),
            get(e, "overall", "pixel_mae"), get(e, "overall", "ndvi_mae"), get(e, "overall", "trough_ndvi_mae"),
            get(e, "overall", "drop_amplitude_error")]


cols = ["ENS IID", "ENS OOD", "SSIM IID", "Seas. pix MAE", "Seas. NDVI MAE", "Seas. DRR", "Seas. DHR", "Seas. PDC",
        "Ext. pix MAE", "Ext. NDVI MAE", "Ext. trough MAE", "Ext. DAE"]
for method in ("decoder", "probe"):
    print(f"\n### {method}\n| model | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 1))
    for name, label in MODELS:
        print(f"| {label} | " + " | ".join(f"{v:.4f}" for v in row(name, method)) + " |")
print("\n### persistence (same for all)\n| " + " | ".join(f"{v:.4f}" for v in row("ac_meteo_res", "persistence")) + " |")
