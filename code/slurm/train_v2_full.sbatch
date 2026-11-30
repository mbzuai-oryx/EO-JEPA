#!/bin/bash
#SBATCH --job-name=eoj-v2-train
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --exclude=gpu-02,gpu-05,gpu-51,gpu-54,gpu-55
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/v2-train-%j.out
# B3 full run (approved 30 GPU-h, 2026-10-14), two chained 24 h jobs resuming from last.pt.
# First job: checks the smoke run (finite losses) and sizes total_steps so training fits ~28.5 GPU-h at the smoke's
# measured s/step (cap 30k), written to <run>/total_steps.txt; the second job reuses it (same cosine schedule).
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
RUN=/nfs-stor/diaa.abuhani/eojepa/runs/v2_gen
SMOKE=/nfs-stor/diaa.abuhani/eojepa/runs/v2_gen_smoke/log.jsonl
mkdir -p $RUN
if [ ! -f $RUN/total_steps.txt ]; then
  $PY - "$SMOKE" > $RUN/total_steps.txt <<'PY'
import json, math, sys
r = [json.loads(l) for l in open(sys.argv[1])]
tr = [x for x in r if "loss" in x and "step" in x]
assert all(math.isfinite(x["loss"]) for x in tr), "non-finite smoke loss"
a, b = [x for x in tr if x["step"] == 50][0], tr[-1]
sps = (b["time_min"] - a["time_min"]) * 60 / (b["step"] - a["step"])
print(min(30000, int(28.5 * 3600 / sps) // 1000 * 1000))
print(f"smoke {sps:.2f} s/step", file=sys.stderr)
PY
fi
N=$(cat $RUN/total_steps.txt)
echo "total_steps=$N"
$PY -u -W ignore train_v2.py --config configs/v2_gen.yaml optim.total_steps=$N ${OVR:-}
