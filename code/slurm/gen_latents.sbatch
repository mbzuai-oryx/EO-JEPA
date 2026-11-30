#!/bin/bash
#SBATCH --job-name=eoj-gen-enc
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --exclude=gpu-02,gpu-05,gpu-51,gpu-54,gpu-55
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/gen-enc-%j.out
# B1 (ARGS="--check 64"): EO-VAE reconstruction check on GreenEarthNet val cubes. B2 (default): latents for all splits.
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
$PY -u -W ignore scripts/gen/encode_gen_latents.py --workers 14 ${ARGS:-}
