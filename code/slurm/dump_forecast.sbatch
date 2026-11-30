#!/bin/bash
#SBATCH --job-name=eoj-v2-dump
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --exclude=gpu-02,gpu-05,gpu-51,gpu-54,gpu-55
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/v2-dump-%j.out
# Forecast latents for the Contextformer-decoder experiment (scripts/gen/dump_forecast_latents.py).
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
$PY -u -W ignore scripts/gen/dump_forecast_latents.py --splits val_chopped ood-t_chopped ood-s_chopped ood-st_chopped --members 4 --members_nw 2
$PY -u -W ignore scripts/gen/dump_forecast_latents.py --splits train --members 2
