#!/bin/bash
#SBATCH --job-name=eoj-flow
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=10:30:00
#SBATCH --exclude=gpu-05,gpu-51,gpu-54
#SBATCH --requeue
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/stage2_ac_hybrid_flow-%j.out
# Hybrid + flow-matching EO-VAE head, warm-started from the frozen-DOFA hybrid (configs/stage2_ac_hybrid_flow.yaml).
# A 40-step smoke run goes first (fresh runs only); the real run stops at run.budget_h = 9.5 h, inside the time limit.
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
if [ ! -f /nfs-stor/diaa.abuhani/eojepa/runs/stage2_ac_hybrid_flow/last.pt ]; then
  rm -rf /nfs-stor/diaa.abuhani/eojepa/runs/smoke_flow
  $PY -u train_stage2_ac.py --config configs/stage2_ac_hybrid_flow.yaml optim.total_steps=40 optim.warmup=5 \
    run.val_every=40 run.log_every=10 data.limit_train=96 data.limit_val=16 run.dir=/nfs-stor/diaa.abuhani/eojepa/runs/smoke_flow
fi
$PY -u train_stage2_ac.py --config configs/stage2_ac_hybrid_flow.yaml "$@"
