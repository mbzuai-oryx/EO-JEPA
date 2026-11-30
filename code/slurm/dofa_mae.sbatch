#!/bin/bash
#SBATCH --job-name=eoj-dofa-mae
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --exclude=gpu-05,gpu-51,gpu-54
#SBATCH --requeue
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/dofa_mae-%j.out
# Resumable: reruns continue from runs/dofa_mae/last.pt. Chain with --dependency=afterany:<jobid>.
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
$PY -u train_dofa_mae.py --config configs/dofa_mae.yaml "$@"
