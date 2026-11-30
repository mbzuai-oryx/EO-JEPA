#!/bin/bash
#SBATCH --job-name=eoj-comboB
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --exclude=gpu-05,gpu-51,gpu-54,gpu-55
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/comboB-%j.out
# Combined GPU job (submit limit): (1) seasonal guidance/decay shard 1 (frozen decoder), (2) response mode (Tessera off)
# long-horizon tracks with the aligned decoder. Steps are independent.
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
R=/nfs-stor/diaa.abuhani/eojepa
ALN=$R/runs/decoder_align/best.pt; FT=$R/runs/eovae_ft/best.pt
step() { echo "=== STEP $1 $(date -Is)"; shift; "$@" || echo "=== STEP FAILED (exit $?)"; }
step "1 seasonal guide shard 1" $PY -u -W ignore eval_long.py --bench seasonal_long --methods --guide 0 0.5 \
     --decay 0.5 0.75 --no_persistence --shard 1 --n_shards 2 --workers 14
for b in extreme_long seasonal_long; do
  step "2-$b response mode" $PY -u -W ignore eval_long.py --bench $b --name hybrid_aligned_long --vae_ckpt $ALN \
       --enc_vae_ckpt $FT --methods --response --no_persistence --workers 14
done
echo "=== ALL DONE $(date -Is)"
