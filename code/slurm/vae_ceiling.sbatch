#!/bin/bash
#SBATCH --job-name=eoj-vaeceil
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --exclude=gpu-05,gpu-51,gpu-54
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/vaeceil-%j.out
# EO-VAE reconstruction ceiling on the EO-WM benchmarks and EN21 test splits. Args pass to eval_vae_ceiling.py.
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
$PY -u -W ignore eval_vae_ceiling.py --workers 14 "$@"
