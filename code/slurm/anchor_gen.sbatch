#!/bin/bash
#SBATCH --job-name=eoj-anchor-gen
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/anchor-gen-%j.out
# GreenEarthNet: per-pixel level anchoring fitted on val_chopped (scripts/gen/anchor_gen.py), official scoring.
set -euo pipefail
cd /home/diaa.abuhani/eojepa/code
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/nfs-stor/diaa.abuhani/eojepa/envs/gen_baselines/bin/python
P=/nfs-stor/diaa.abuhani/eojepa/preds/gv1_hybrid_nc
S=/nfs-stor/diaa.abuhani/eojepa/scores/gv1_hybrid
mkdir -p results/experiments/scores
for m in ${MODES:-forecast no_tessera}; do
  echo "=== $m $(date -Iseconds)"
  $PY -u scripts/gen/anchor_gen.py fit --pred $P/$m --workers 16
  $PY -u scripts/gen/anchor_gen.py write --pred $P/$m --out $P/${m}_anchor --workers 16
  $PY -u scripts/gen/score_gen.py $P/${m}_anchor $S/${m}_anchor --workers 16
  cp $P/${m}_anchor.json results/experiments/scores/gv1_hybrid_${m}_anchor_fit.json
  for f in $S/${m}_anchor/*/summary.json; do cp $f results/experiments/scores/gv1_hybrid_${m}_anchor_$(basename $(dirname $f)).json; done
done
