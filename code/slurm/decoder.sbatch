#!/bin/bash
#SBATCH --job-name=eoj-decoder
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --exclude=gpu-05,gpu-51,gpu-54
#SBATCH --requeue
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/decoder-%j.out
# Resumable: reruns continue from runs/decoder/last.pt. Chain with --dependency=afterany:<jobid>.
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
$PY -u train_decoder.py --config configs/decoder.yaml "$@"
