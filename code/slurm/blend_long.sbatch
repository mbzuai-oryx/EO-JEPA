#!/bin/bash
#SBATCH --job-name=eoj-blend
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/blend-long-%j.out
# Cross-fitted per-chunk blend (scripts/blend_long.py) for one long track, then its official ENS.
# SPLIT=<split> VARIANTS="forecast no_weather ..." sbatch slurm/blend_long.sbatch
set -euo pipefail
NEED_GPU=0 source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
P=/nfs-stor/diaa.abuhani/eojepa/preds/${NAME:-hybrid_frozen_long}
$PY -u scripts/blend_long.py --split $SPLIT --variants $VARIANTS --preds $P --workers 48
$PY -u scripts/score_ens.py --split $SPLIT --preds $P --methods blend_oof --workers 64 2>&1 | grep -v 'it/s\|s/it\|%|'
