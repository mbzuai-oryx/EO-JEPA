#!/bin/bash
#SBATCH --job-name=eoj-scorero
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/scorero-%x-%j.out
# Official ENS for one read-out's predictions. Usage: sbatch -J <name> slurm/score_readout.sbatch <name>
set -euo pipefail
NEED_GPU=0 source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
export PYTHONWARNINGS=ignore
for s in iid_test_split ood_test_split; do
  $PY -u scripts/score_ens.py --split $s --preds /nfs-stor/diaa.abuhani/eojepa/preds/readout_$1 --workers 16 2>&1 | grep -v 'it/s\|s/it\|%|'
done
