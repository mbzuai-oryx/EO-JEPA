#!/bin/bash
#SBATCH --job-name=eoj-tradeoff
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=7:00:00
#SBATCH --exclude=gpu-05,gpu-51,gpu-54
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/tradeoff-%j.out
# Accuracy / drop-size trade-off of the hybrid (inference only): weather guidance sweep and weather-timing ensembles,
# on the held-out training cubes (operating point) and both EO-WM benchmarks. A 4-window smoke pass runs first.
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
CK=/nfs-stor/diaa.abuhani/eojepa/runs/stage2_ac_hybrid_frozen/best.pt
$PY -u -W ignore eval_hybrid.py --ckpt $CK --mode tradeoff --name smoke_tradeoff --limit 4 --val --splits --workers 8
$PY -u -W ignore eval_hybrid.py --ckpt $CK --mode tradeoff --name tradeoff_hybrid_frozen --val --splits --workers 14
