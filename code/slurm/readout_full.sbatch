#!/bin/bash
#SBATCH --job-name=eoj-ro
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=16:00:00
#SBATCH --exclude=gpu-05,gpu-51,gpu-54
#SBATCH --requeue
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/ro-%x-%j.out
# Train a residual read-out, then run both EO-WM benchmarks and IID/OOD test predictions with it (one GPU job,
# to stay under the 4-queued-GPU-jobs limit). Resumable. Usage: sbatch -J <name> slurm/readout_full.sbatch <name>
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
$PY -u -W ignore train_decoder.py --config configs/readout_$1.yaml
CK=/nfs-stor/diaa.abuhani/eojepa/runs/readout_$1/best.pt
for b in seasonal extreme; do $PY -u -W ignore eval_eowm.py --decoder_ckpt $CK --bench $b --workers 14; done
for s in iid_test_split ood_test_split; do $PY -u -W ignore predict_en21.py --decoder_ckpt $CK --split $s --workers 14; done
