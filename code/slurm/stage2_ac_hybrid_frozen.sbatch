#!/bin/bash
#SBATCH --job-name=eoj-hybridF
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --exclude=gpu-02,gpu-05,gpu-51,gpu-54,gpu-55
#SBATCH --requeue
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/stage2_ac_hybrid_frozen-%j.out
# Hybrid world model (configs/stage2_ac_hybrid_frozen.yaml). Resumable from runs/stage2_ac_hybrid_frozen/last.pt.
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
$PY -u train_stage2_ac.py --config configs/stage2_ac_hybrid_frozen.yaml "$@"
