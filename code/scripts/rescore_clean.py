"""Re-score every saved prediction set without the test cubes the leakage audit flags (scripts/leakage_check.py:
same ground as an EN21 train cube with overlapping dates), to show whether train/test overlap in the official splits
moves any number. Official ENS from the per-cube *_data.json (toolkit 0.3.11: per-component mean over cubes, harmonic
mean of the four); the full-set value is checked against the stored *_ens.json. Bench JSONs (eval/*/extreme_summer,
seasonal_pairs) are re-averaged from per_sample.
Writes results/experiments/leakage/rescore_clean.json."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

R = Path("/nfs-stor/diaa.abuhani/eojepa")
OUT = Path(__file__).resolve().parents[2] / "results/experiments/leakage"
COMP = ("MAD", "OLS", "EMD", "SSIM")
ENS_KEYS = {"MAD": "Value (MAD)", "OLS": "Trend (OLS)", "EMD": "Distribution (EMD)", "SSIM": "Perceptual (SSIM)"}


def cid(s: str) -> str:
    s = s.rsplit("/", 1)[-1]
    s = s[len("context_"):] if s.startswith("context_") else s
    return s[:-4] if s.endswith(".npz") else s


def ens(rows):
    m = {c: float(np.nanmean([np.nan if r[c] is None else r[c] for r in rows])) for c in COMP}
    m["ENS"] = 4 / sum(1 / m[c] for c in COMP)
    return m


def main():
    rep = json.load(open(OUT / "report.json"))
    flagged = {split: {cid(i) for i in v["leak_ids"]} for k, v in rep.items() if "/" in k
               for split in [k.split("/", 1)[1]]}
    res, worst = {}, 0.0
    for split in ("extreme_test_split", "seasonal_test_split", "iid_test_split", "ood_test_split"):
        bad = flagged.get(split, set())
        for f in sorted(R.glob(f"preds/*/{split}/*_data.json")):
            d = json.load(open(f))
            rows = {cid(k): v[0] for k, v in d.items() if v and isinstance(v[0], dict) and "MAD" in v[0]}
            if not rows:
                continue
            full = ens(list(rows.values()))
            clean = ens([v for k, v in rows.items() if k not in bad])
            ref = f.with_name(f.name.replace("_data.json", "_ens.json"))
            stored = json.load(open(ref))["EarthNetScore"] if ref.exists() else None
            key = f"{f.parts[-3]}/{split}/{f.name[:-len('_data.json')]}"
            res[key] = {"n": len(rows), "n_flagged": len(bad & set(rows)), "ens_full": full["ENS"],
                        "ens_stored": stored, "ens_clean": clean["ENS"], "delta": clean["ENS"] - full["ENS"]}
            worst = max(worst, abs(clean["ENS"] - full["ENS"]))
            chk = "" if stored is None or abs(stored - full["ENS"]) < 5e-4 else "  (!) recompute differs from stored"
            print(f"{key:70s} n={len(rows):5d} flagged={res[key]['n_flagged']:4d}  ENS full {full['ENS']:.4f} "
                  f"clean {clean['ENS']:.4f}  d={clean['ENS'] - full['ENS']:+.4f}{chk}", flush=True)
    bench_split = {"extreme_summer": "extreme_test_split", "seasonal_pairs": "seasonal_test_split"}
    for f in sorted(R.glob("eval/*/*/*.json")):
        if f.parent.name not in bench_split:
            continue
        d = json.load(open(f))
        if not isinstance(d, dict) or "per_sample" not in d:
            continue
        bad = flagged.get(bench_split[f.parent.name], set())
        ps = d["per_sample"]
        keep = [s for s in ps if cid(s["sample_id"]) not in bad]
        mets = [k for k, v in ps[0].items() if isinstance(v, (int, float)) and k != "sample_id"]
        out = {m: {"full": float(np.nanmean([s[m] for s in ps if s.get(m) is not None])),
                   "clean": float(np.nanmean([s[m] for s in keep if s.get(m) is not None]))} for m in mets}
        key = f"bench/{f.parts[-3]}/{f.parent.name}/{f.stem}"
        res[key] = {"n": len(ps), "n_flagged": len(ps) - len(keep), "metrics": out}
        show = [m for m in ("ens", "pixel_mae", "ndvi_mae", "drop_amplitude_error") if m in out]
        print(f"{key:70s} n={len(ps):5d} flagged={len(ps) - len(keep):4d}  " +
              "  ".join(f"{m} {out[m]['full']:.4f}->{out[m]['clean']:.4f}" for m in show), flush=True)
    json.dump(res, open(OUT / "rescore_clean.json", "w"), indent=1)
    print(f"max |delta ENS| over prediction sets: {worst:.4f}")


if __name__ == "__main__":
    main()
