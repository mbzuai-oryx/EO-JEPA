#!/bin/bash
#SBATCH --job-name=eoj-eovae
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --exclude=gpu-05,gpu-51,gpu-54
#SBATCH --requeue
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/eovae-%j.out
# EO-VAE fine-tuning on EarthNet2021 (train_eovae.py). Resumable from runs/eovae_ft/last.pt.
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
$PY -u -W ignore train_eovae.py --config configs/eovae_ft.yaml "$@"
