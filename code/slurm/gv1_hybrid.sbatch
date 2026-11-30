#!/bin/bash
#SBATCH --job-name=eoj-gv1-train
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --exclude=gpu-02,gpu-05,gpu-51,gpu-54,gpu-55
#SBATCH --requeue
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/gv1-train-%j.out
# Hybrid world model (configs/gv1_hybrid.yaml). Resumable from runs/gv1_hybrid/last.pt.
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
$PY -u train_stage2_ac.py --config configs/gv1_hybrid.yaml "$@"
