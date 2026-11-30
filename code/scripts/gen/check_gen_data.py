"""Real-data check of the v2 inputs before training (added after the 2026-10-17 time-units bug): per split, latent
meta names == weather names, start dates within the split's years, raw forcing NaN fraction, normalised forcing and
date features finite and of sane magnitude, and a few items through GenLatents. Fails loudly."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.greenearthnet import WORK, GenLatents  # noqa: E402

YEARS = {"train": (2017, 2020), "val_chopped": (2020, 2020), "ood-t_chopped": (2021, 2022),
         "ood-s_chopped": (2017, 2019), "ood-st_chopped": (2021, 2022), "iid_chopped": (2017, 2020)}


def main():
    wx = sys.argv[1] if len(sys.argv) > 1 else "weather"              # gen/<wx>: weather | weather_era5land
    st = np.load(WORK / wx / "stats.npz")
    stats = {"mean": st["mean"], "std": st["std"]}
    assert np.isfinite(stats["mean"]).all() and np.isfinite(stats["std"]).all(), "non-finite forcing stats"
    for split, (y0, y1) in YEARS.items():
        m = json.loads((WORK / "latents" / f"{split}_meta.json").read_text())
        wn = json.loads((WORK / wx / f"{split}_names.json").read_text())
        assert m["name"] == wn, f"{split}: latent and weather cube order differ"
        yrs = np.array([int(s[:4]) for s in m["start"]])
        assert ((yrs >= y0 - 1) & (yrs <= y1)).all(), f"{split}: start years {yrs.min()}..{yrs.max()}"
        d = np.load(WORK / wx / f"{split}_daily.npy", mmap_mode="r")
        miss = float(np.isnan(np.asarray(d[:, :, 0])).mean())
        assert miss < 0.01, f"{split}: {miss:.3f} of ERA5 days missing"
        ds = GenLatents(split, stats, weather=wx)
        for i in np.linspace(0, len(ds) - 1, 8).astype(int):
            it = ds[int(i)]
            f, dt_ = it["forcing"].numpy(), it["date"].numpy()
            assert np.isfinite(f).all() and np.abs(f).max() < 50, f"{split}[{i}] forcing max {np.abs(f).max():.1f}"
            assert np.isfinite(dt_).all() and np.abs(dt_).max() <= 2, f"{split}[{i}] date {dt_}"
            assert it["vae"].shape == (30, 256, 128)
        print(f"{split}: {len(ds)} cubes OK, years {yrs.min()}-{yrs.max()}, ERA5 missing {miss:.4f}", flush=True)
    print(f"all splits OK ({wx}, forcing dim {len(stats['mean'])})", flush=True)


if __name__ == "__main__":
    main()
