#!/bin/bash
#SBATCH --job-name=eoj-score
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/score-%j.out
# Official EarthNetScore for every method on IID and OOD test.
set -euo pipefail
NEED_GPU=0 source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
export PYTHONWARNINGS=ignore
for s in iid_test_split ood_test_split; do
  $PY -u scripts/score_ens.py --split $s --workers 64 "$@" 2>&1 | grep -v 'it/s\|s/it\|%|'
done
