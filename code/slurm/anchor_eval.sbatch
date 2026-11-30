#!/bin/bash
#SBATCH --job-name=eoj-anc-eval
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --exclude=gpu-05,gpu-51,gpu-54,gpu-55,gpu-06,gpu-01,gpu-08
#SBATCH --time=24:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/anchor-eval-%j.out
# Prior-year anchor model, 10-step protocol of the scratch ablation: frozen EO-VAE decoder; forecast (anchor on) and
# no_anchor (same weights, anchor switched off) + persistence; EO-WM extreme + seasonal benchmarks, EN21 IID/OOD preds.
set -uo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
R=/nfs-stor/diaa.abuhani/eojepa
for d in $R/eval/anchor_frozen $R/preds/anchor_frozen; do
  [ -e $d ] && { echo "=== $d exists; refusing to overwrite"; exit 1; }
done
$PY -u -W ignore eval_hybrid.py --ckpt $R/runs/stage2_ac_hybrid_frozen_anchor/best.pt --mode anchor \
    --vae_ckpt $R/runs/eovae_ft/best.pt --name anchor_frozen --workers 14
echo "=== ALL DONE $(date -Is)"
