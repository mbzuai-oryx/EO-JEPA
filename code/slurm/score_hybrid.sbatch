#!/bin/bash
#SBATCH --job-name=score_hybrid
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/scorehy-%j.out
# Official ENS for every hybrid method (8 methods x 2 splits). Usage: sbatch slurm/score_hybrid.sbatch <preds name>
set -euo pipefail
NEED_GPU=0 source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
export PYTHONWARNINGS=ignore
for s in ${SPLITS:-iid_test_split ood_test_split}; do
  $PY -u scripts/score_ens.py --split $s --preds /nfs-stor/diaa.abuhani/eojepa/preds/$1 --workers 16 \
    --methods ${METHODS:-forecast nocond no_weather no_tessera no_dem no_date vae_oracle persistence} 2>&1 | grep -v 'it/s\|s/it\|%|'
done
