#!/bin/bash
#SBATCH --job-name=eoj-score-long
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=48:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/score-long-%j.out
# Official EarthNetScore + per-frame tables for the long-horizon tracks.
set -euo pipefail
NEED_GPU=0 source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
N=${NAME:-hybrid_frozen_long}
for s in ${SPLITS:-extreme_test_split seasonal_test_split}; do
  $PY -u scripts/score_ens.py --split $s --preds /nfs-stor/diaa.abuhani/eojepa/preds/$N \
    --methods ${METHODS:-forecast no_weather persistence} --workers 64 2>&1 | grep -v 'it/s\|s/it\|%|'
done
