#!/bin/bash
#SBATCH --job-name=eoj-smoke
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=gpu-debug-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --exclude=gpu-05,gpu-51,gpu-54
#SBATCH --requeue
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/smoke-%j.out
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
$PY -u smoke_test.py
