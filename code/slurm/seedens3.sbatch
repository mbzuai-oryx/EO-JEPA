#!/bin/bash
#SBATCH --job-name=eoj-seedens3
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/seedens3-%j.out
# EarthNet2021 IID/OOD: mean of world-model seeds 0, 1 and 2 (aligned decoder), official ENS.
set -euo pipefail
NEED_GPU=0 source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
P=/nfs-stor/diaa.abuhani/eojepa/preds
for s in iid_test_split ood_test_split; do
  $PY -u scripts/seed_ensemble.py --split $s --out $P/seedens3_aligned \
    --members $P/readout_hybrid_aligned $P/ens_hybrid_aligned_s1 $P/ens_hybrid_aligned_s2 --workers 32
  $PY -u scripts/score_ens.py --split $s --preds $P/seedens3_aligned --methods forecast --workers 32 \
    2>&1 | grep -v 'it/s\|s/it\|%|'
done
