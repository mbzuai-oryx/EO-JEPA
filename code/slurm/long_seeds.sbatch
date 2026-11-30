#!/bin/bash
#SBATCH --job-name=eoj-long-seed
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --exclude=gpu-05,gpu-51,gpu-54,gpu-55,gpu-06,gpu-01,gpu-08
#SBATCH --time=12:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/long-seed-%j.out
# Long-horizon seeds for the V-JEPA-2-init vs scratch ablation: EN21 Extreme (200 d) and Seasonal (700 d) tracks,
# frozen EO-VAE decoder, forecast only. RUNS="name=ckpt [name=ckpt ...]" evaluated in order. Checkpoints trained on
# Jebel store Jebel paths; EOJ_SRC_ROOT maps them to CSCC (paths.py).
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
export EOJ_SRC_ROOT=/home/Salman.Khan/diaa.abuhani/eojepa_data
FT=/nfs-stor/diaa.abuhani/eojepa/runs/eovae_ft/best.pt
for run in $RUNS; do
  name=${run%%=*}; ck=${run#*=}
  for b in extreme_long seasonal_long; do
    echo "=== $name $b $(date -Is) ckpt=$ck"
    $PY -u -W ignore eval_long.py --bench $b --ckpt $ck --name $name --vae_ckpt $FT --methods forecast \
        --no_persistence --workers 14 || echo "=== FAILED $name $b"
  done
done
echo "=== ALL DONE $(date -Is)"
