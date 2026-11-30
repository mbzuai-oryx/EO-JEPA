#!/bin/bash
#SBATCH --job-name=eoj-ensbench
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=6:00:00
#SBATCH --exclude=gpu-05,gpu-51,gpu-54
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/ensbench-%j.out
# EarthNetScore on the EO-WM Extreme Summer and Seasonal benchmarks (EO-WM protocol, eval/eowm_ens.py) for the hybrid
# (w = 1, w = 0.5, persistence; frozen decoder and the forecast-aligned decoder) and the previous best model with a trained read-out (DOFA + Tessera).
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
CK=/nfs-stor/diaa.abuhani/eojepa/runs/stage2_ac_hybrid_frozen/best.pt
$PY -u -W ignore eval_hybrid.py --ckpt $CK --mode tradeoff --only forecast cfg_0.50 persistence \
  --name ens_hybrid_frozen --splits --workers 14
# same forecasts decoded by the decoder fine-tuned on forecast tokens (train_decoder_align.py)
if [ -f /nfs-stor/diaa.abuhani/eojepa/runs/decoder_align/best.pt ]; then
  $PY -u -W ignore eval_hybrid.py --ckpt $CK --mode tradeoff --only forecast cfg_0.50 \
    --vae_ckpt /nfs-stor/diaa.abuhani/eojepa/runs/decoder_align/best.pt --name ens_hybrid_aligned --splits --workers 14
fi
for b in extreme seasonal; do
  $PY -u -W ignore eval_eowm.py --decoder_ckpt /nfs-stor/diaa.abuhani/eojepa/runs/readout_ac_meteo_tessera_dofa_res/best.pt \
    --bench $b --workers 14
done
