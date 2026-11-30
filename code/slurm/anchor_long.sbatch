#!/bin/bash
#SBATCH --job-name=eoj-anchor
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/anchor-long-%j.out
# Seasonal-anchor baseline (same-time-of-year context pixel) for the seasonal track, then its official ENS.
set -euo pipefail
NEED_GPU=0 source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
P=/nfs-stor/diaa.abuhani/eojepa/preds/hybrid_frozen_long
$PY -u scripts/blend_long.py --split seasonal_test_split --variants forecast --preds $P --workers 48 --anchor_only
$PY -u scripts/score_ens.py --split seasonal_test_split --preds $P --methods seasonal_anchor --workers 64 2>&1 | grep -v 'it/s\|s/it\|%|'
