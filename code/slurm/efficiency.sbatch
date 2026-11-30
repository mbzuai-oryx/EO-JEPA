#!/bin/bash
#SBATCH --job-name=eoj-eff
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=gpu-debug-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --exclude=gpu-02,gpu-05,gpu-51,gpu-54,gpu-55
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/eff-%j.out
# Parameters, FLOPs and latency per cube: hybrid pipeline vs Earthformer (scripts/efficiency.py). Inference only.
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
export PYTHONPATH=/nfs-stor/diaa.abuhani/eojepa/pylib_eovae:${PYTHONPATH:-}
$PY -u -W ignore scripts/efficiency.py
