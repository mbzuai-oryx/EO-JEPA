#!/bin/bash
#SBATCH --job-name=eoj-evalhy
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=8:00:00
#SBATCH --exclude=gpu-02,gpu-05,gpu-51,gpu-54,gpu-55
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/evalhy-%j.out
# Hybrid evaluation: EO-WM benchmarks + EN21 test predictions for the full model, every input ablation, the EO-VAE
# ceiling and persistence (eval_hybrid.py).
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
$PY -u -W ignore eval_hybrid.py --workers 14 "$@"
