#!/bin/bash
#SBATCH --job-name=eoj-cfdec
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=07:00:00
#SBATCH --exclude=gpu-02,gpu-05,gpu-51,gpu-54,gpu-55
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/cfdec-%j.out
# Contextformer decoder of our forecast latents (scripts/gen/cf_decoder.py). ARGS e.g.
#   "--train --run .../runs/cf_decoder"  |  "--train --no_latents --run .../runs/cf_decoder_ctrl"
#   "--predict --run ... --out ... [--latents nw]"
set -euo pipefail
cd /home/diaa.abuhani/eojepa/code
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is) args=${ARGS}"
/nfs-stor/diaa.abuhani/eojepa/envs/gen_baselines/bin/python -u -W ignore scripts/gen/cf_decoder.py ${ARGS}
