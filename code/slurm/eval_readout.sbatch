#!/bin/bash
#SBATCH --job-name=eoj-evalro
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=10:00:00
#SBATCH --exclude=gpu-05,gpu-51,gpu-54
#SBATCH --requeue
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/evalro-%x-%j.out
# IID/OOD test predictions (for ENS) + EO-WM Seasonal and Extreme benchmarks for one read-out.
# Usage: sbatch -J <name> slurm/eval_readout.sbatch /l/.../runs/readout_<name>/best.pt
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
for b in seasonal extreme; do $PY -u -W ignore eval_eowm.py --decoder_ckpt "$1" --bench $b --workers 14; done
for s in iid_test_split ood_test_split; do $PY -u -W ignore predict_en21.py --decoder_ckpt "$1" --split $s --workers 14; done
