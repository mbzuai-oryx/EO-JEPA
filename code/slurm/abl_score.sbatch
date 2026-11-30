#!/bin/bash
#SBATCH --job-name=eoj-abl-score
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/abl-score-%j.out
# Official ENS for the ablation's EN21 predictions (NAME), and the long tracks when LONG=1.
set -euo pipefail
NEED_GPU=0 source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
P=/nfs-stor/diaa.abuhani/eojepa/preds
for s in iid_test_split ood_test_split; do
  $PY -u scripts/score_ens.py --split $s --preds $P/$NAME --methods forecast latent_persistence vae_oracle \
    --workers 32 2>&1 | grep -v 'it/s\|s/it\|%|'
done
if [ "${LONG:-0}" = 1 ]; then
  for s in extreme_test_split seasonal_test_split; do
    $PY -u scripts/score_ens.py --split $s --preds $P/${NAME}_long --methods forecast --workers 32 2>&1 \
      | grep -v 'it/s\|s/it\|%|'
  done
fi
