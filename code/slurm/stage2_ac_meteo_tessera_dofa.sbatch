#!/bin/bash
#SBATCH --job-name=eoj-ac-tesdofa
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --exclude=gpu-05,gpu-51,gpu-54
#SBATCH --requeue
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/stage2_ac_meteo_tessera_dofa-%j.out
# Resumable: reruns continue from runs/stage2_ac_meteo_tessera_dofa/last.pt. Chain with --dependency=afterany:<jobid>.
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
$PY -u train_stage2_ac.py --config configs/stage2_ac_meteo_tessera_dofa.yaml "$@"
