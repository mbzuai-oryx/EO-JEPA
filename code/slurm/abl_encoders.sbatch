#!/bin/bash
#SBATCH --job-name=eoj-abl-enc
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --exclude=gpu-05,gpu-51,gpu-54,gpu-55
#SBATCH --time=08:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/abl-enc-%j.out
# Encoder-vs-predictor ablation, part 1: encoders + decoder with NO predictor (latent_persistence), next to the full
# V-JEPA-initialised model (forecast) and the EO-VAE ceiling (vae_oracle); frozen decoder throughout.
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
R=/nfs-stor/diaa.abuhani/eojepa/runs
$PY -u -W ignore eval_hybrid.py --ckpt $R/stage2_ac_hybrid_frozen/best.pt --mode encoders \
     --vae_ckpt $R/eovae_ft/best.pt --name encoders_frozen --workers 14
