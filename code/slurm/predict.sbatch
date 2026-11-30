#!/bin/bash
#SBATCH --job-name=eoj-predict
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --exclude=gpu-05,gpu-51,gpu-54
#SBATCH --requeue
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/predict-%j.out
# Test-split predictions (probe, decoder, oracle, persistence) for ENS scoring.
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
for s in iid_test_split ood_test_split; do
  $PY -u predict_en21.py --split $s --workers 14 "$@"
done
