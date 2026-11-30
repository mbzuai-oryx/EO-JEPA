#!/bin/bash
#SBATCH --job-name=eoj-decalign
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --exclude=gpu-05,gpu-51,gpu-54
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/decalign-%j.out
# Decoder-alignment diagnostic: (1) smoke on 32 cubes, (2) cache the hybrid's forecast tokens for the training and
# held-out cubes, (3) fine-tune the EO-VAE decoder on them for 10 epochs (stops at 9 h of training).
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
$PY -u -W ignore scripts/cache_forecast_tokens.py --tag smoke --limit 32 --workers 8
$PY -u -W ignore train_decoder_align.py --tag smoke --epochs 1 --out /nfs-stor/diaa.abuhani/eojepa/runs/smoke_decalign --workers 8
$PY -u -W ignore scripts/cache_forecast_tokens.py --tag hybrid_frozen --workers 14
$PY -u -W ignore train_decoder_align.py --tag hybrid_frozen --epochs 10 --budget_h 8.5
