#!/bin/bash
#SBATCH --job-name=eoj-anc-score
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/anchor-score-%j.out
# Official ENS of the anchor model's EN21 IID/OOD predictions (slurm/anchor_eval.sbatch): anchor on vs off.
set -uo pipefail
NEED_GPU=0 source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
P=/nfs-stor/diaa.abuhani/eojepa/preds/anchor_frozen
for s in iid_test_split ood_test_split; do
  $PY -u scripts/score_ens.py --split $s --preds $P --methods forecast no_anchor --workers 32 2>&1 | grep -v 'it/s\|s/it\|%|'
  for m in forecast no_anchor; do echo "=== $s $m: $(cat $P/$s/${m}_ens.json 2>/dev/null)"; done
done
echo "=== ALL DONE $(date -Is)"
