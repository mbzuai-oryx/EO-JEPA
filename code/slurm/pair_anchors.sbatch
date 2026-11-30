#!/bin/bash
#SBATCH --job-name=eoj-anchors
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/anchors-%j.out
# Prior-year anchors (scripts/pair_anchors.py): train first (builds the token-validity cache), then the test splits.
NEED_GPU=0 source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for s in train iid_test_split ood_test_split; do
  $PY -u -W ignore scripts/pair_anchors.py --split $s --workers 32 || echo "=== FAILED $s"
done
