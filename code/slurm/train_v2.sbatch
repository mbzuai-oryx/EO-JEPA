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
# B3: v2 forcing world model (CRPS ensemble) on GreenEarthNet. Resumable from last.pt; budget_h 22.5 < --time.
# Smoke: OVR="optim.total_steps=200 run.val_every=100 run.val_batches=10 data.limit=400 run.dir=/nfs-stor/diaa.abuhani/eojepa/runs/v2_gen_smoke"
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
$PY -u -W ignore train_v2.py --config configs/v2_gen.yaml ${OVR:-}
