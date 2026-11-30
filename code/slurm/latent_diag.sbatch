#!/bin/bash
#SBATCH --job-name=eoj-ldiag
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=16:00:00
#SBATCH --exclude=gpu-05,gpu-51,gpu-54
#SBATCH --requeue
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/ldiag-%j.out
# Latent diagnostic: for each variant, an oracle read-out on frozen DOFA future tokens (no predictor), then both
# EO-WM benchmarks and IID/OOD predictions. Usage: sbatch slurm/latent_diag.sbatch <variant> [<variant> ...]
# SMOKE=1: 30 training steps on 64 cubes, 8 windows per benchmark, no test-split predictions.
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
for n in "$@"; do
  if [ "${SMOKE:-0}" = 1 ]; then
    $PY -u -W ignore train_decoder.py --config configs/readout_diag_$n.yaml optim.total_steps=30 run.val_every=30 \
      data.limit_train=64 data.limit_val=16 run.dir=/nfs-stor/diaa.abuhani/eojepa/runs/smoke_diag_$n
    CK=/nfs-stor/diaa.abuhani/eojepa/runs/smoke_diag_$n/best.pt
    for b in seasonal extreme; do $PY -u -W ignore eval_eowm.py --decoder_ckpt $CK --bench $b --workers 8 --limit 8; done
    continue
  fi
  $PY -u -W ignore train_decoder.py --config configs/readout_diag_$n.yaml
  CK=/nfs-stor/diaa.abuhani/eojepa/runs/readout_diag_$n/best.pt
  for b in seasonal extreme; do $PY -u -W ignore eval_eowm.py --decoder_ckpt $CK --bench $b --workers 14; done
  for s in iid_test_split ood_test_split; do $PY -u -W ignore predict_en21.py --decoder_ckpt $CK --split $s --workers 14; done
done
