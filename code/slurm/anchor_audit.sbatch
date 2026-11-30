#!/bin/bash
#SBATCH --job-name=eoj-anc-audit
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/anchor-audit-%j.out
# Anchors for the EO-WM benchmark windows (new files anchors/{extreme,seasonal}_windows.*; the train / IID / OOD
# anchor files are read, not rewritten), the anchor leakage audit (scripts/anchor_audit.py), and a loader check.
set -uo pipefail
NEED_GPU=0 source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
A=/nfs-stor/diaa.abuhani/eojepa/anchors
for b in extreme seasonal; do
  [ -e $A/${b}_windows.npz ] && { echo "=== exists: $A/${b}_windows.npz (not overwritten)"; continue; }
  $PY -u scripts/pair_anchors.py --bench $b --workers 32 || { echo "=== FAILED bench $b"; exit 1; }
done
$PY -u scripts/anchor_audit.py || { echo "=== FAILED audit"; exit 1; }
$PY -u - <<'PY' || { echo "=== FAILED loader check"; exit 1; }
import numpy as np
from eval.windows import load_windows
from eval_eowm import SeasonalWindows
from data.earthnet2021 import EarthNet2021Test
from data.cubes import list_cubes
from train_utils import load_config
cfg = load_config("configs/stage2_ac_hybrid_anchor.yaml", [])
d = cfg["data"]
for b in ("extreme", "seasonal"):
    wins = load_windows(b)
    z = np.load(f"{d['anchors']}/{b}_windows.npz")
    i = int(np.flatnonzero((z["row"] >= 0).any(1))[0]) if (z["row"] >= 0).any() else 0
    ds = SeasonalWindows(wins, d["stats"], True, d["era5land"], b, d["tessera"].replace("tessera_train_", f"tessera_{b}_windows_"),
                         vae_latents=d["vae_latents"], anchors=d["anchors"])
    s = ds[i]
    print(b, "window", i, "anchor", tuple(s["anchor"].shape), "ok frac", s["anchor_ok"].float().mean().item())
ps = list_cubes("iid_test_split", d["root"])
z = np.load(f"{d['anchors']}/iid_test_split.npz")
i = int(np.flatnonzero((z["row"] >= 0).any(1))[0])
ds = EarthNet2021Test(ps, d["stats"], d["stats"].replace("stats.npz", "weather_iid_test_split.npz"),
                      d["tessera"].replace("tessera_train_", "tessera_iid_test_split_"), True, d["era5land"],
                      "iid_test_split", vae_latents=d["vae_latents"], anchors=d["anchors"])
s = ds[i]
print("iid cube", i, "anchor", tuple(s["anchor"].shape), "ok frac", s["anchor_ok"].float().mean().item())
print("LOADER OK")
PY
echo "=== ALL DONE $(date -Is)"
