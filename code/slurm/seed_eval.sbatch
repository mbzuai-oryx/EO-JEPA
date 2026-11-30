#!/bin/bash
#SBATCH --job-name=eoj-seed-eval
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=16:00:00
#SBATCH --exclude=gpu-02,gpu-05,gpu-51,gpu-54,gpu-55
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/seed-eval-%j.out
# Seeds option B (user, 2026-10-22): a v1-hybrid world-model seed evaluated like seed 0, with seed 0's forecast-aligned
# decoder (runs/decoder_align): EO-WM Extreme / Seasonal (ENS + EO-WM metrics) and EarthNet2021 IID / OOD predictions
# (eval_hybrid.py, w = 1), then PASTIS early-season crop mapping (eval_pastis.py). Usage: sbatch seed_eval.sbatch <seed>
# ENS for the EarthNet2021 predictions: slurm/score_hybrid.sbatch ens_hybrid_aligned_s<seed> (CPU, METHODS=forecast).
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
S=$1; R=/nfs-stor/diaa.abuhani/eojepa/runs
$PY -u -W ignore eval_hybrid.py --ckpt $R/stage2_ac_hybrid_frozen_s$S/best.pt --mode tradeoff --only forecast \
  --vae_ckpt $R/decoder_align/best.pt --name ens_hybrid_aligned_s$S --workers 14
$PY -u -W ignore eval_pastis.py --ckpt $R/stage2_ac_hybrid_frozen_s$S/best.pt --name stage2_ac_hybrid_frozen_s$S --workers 14
