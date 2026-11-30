"""Extreme Summer metrics on windows that do not overlap an EN21 training cube (same location, overlapping dates).
Uses the saved per-window metrics (no new forecasts). Bins: drop-amplitude tertiles of the full 1,440 windows."""
import json
from pathlib import Path
import numpy as np

E = Path("/nfs-stor/diaa.abuhani/eojepa/eval")
ov = json.load(open("/home/diaa.abuhani/eojepa/results/experiments/audit/overlap_full.json"))
bad = set(ov["extreme_overlapping_windows"])
out = {}
for name, d in [("aligned", "ens_hybrid_aligned"), ("frozen", "ens_hybrid_frozen")]:
    x = json.load(open(E / d / "extreme_summer" / "forecast.json"))
    ps = x["per_sample"]
    amp = np.array([p["drop_amplitude"] for p in ps])
    q = np.quantile(amp, [1 / 3, 2 / 3])
    binof = lambda a: "low" if a <= q[0] else "mid" if a <= q[1] else "high"
    def agg(sel):
        r = {k: float(np.mean([p[k] for p in sel])) for k in ("pixel_mae", "ndvi_mae", "trough_ndvi_mae", "drop_amplitude_error")}
        r["by_bin"] = {b: {k: float(np.mean([p[k] for p in sel if binof(p["drop_amplitude"]) == b]))
                           for k in ("trough_ndvi_mae", "drop_amplitude_error")} | {"n": sum(binof(p["drop_amplitude"]) == b for p in sel)}
                       for b in ("low", "mid", "high")}
        r["n"] = len(sel)
        return r
    out[name] = {"saved_overall": {k: x["overall"][k] for k in ("pixel_mae", "ndvi_mae", "trough_ndvi_mae", "drop_amplitude_error")},
                 "saved_bins": x["overall"]["by_extreme_bin"],
                 "all_recomputed": agg(ps), "clean": agg([p for p in ps if p["sample_id"] not in bad]),
                 "overlapping": agg([p for p in ps if p["sample_id"] in bad])}
print(json.dumps(out, indent=1))
Path("/home/diaa.abuhani/eojepa/results/experiments/audit/extreme_clean.json").write_text(json.dumps(out, indent=1))
