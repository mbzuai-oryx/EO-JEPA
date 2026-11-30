#!/bin/bash
#SBATCH --job-name=eoj-long-score
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/long-seed-score-%j.out
# Official ENS for the long-horizon seed runs (slurm/long_seeds.sbatch); NAMES = prediction folder names.
set -uo pipefail
NEED_GPU=0 source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
P=/nfs-stor/diaa.abuhani/eojepa/preds
for n in $NAMES; do
  for s in extreme_test_split seasonal_test_split; do
    [ -d $P/$n/$s/forecast ] || { echo "=== missing $n/$s"; continue; }
    $PY -u scripts/score_ens.py --split $s --preds $P/$n --methods forecast --workers 32 2>&1 | grep -v 'it/s\|s/it\|%|'
    echo "=== $n $s: $(cat $P/$n/$s/forecast_ens.json 2>/dev/null)"
  done
done
