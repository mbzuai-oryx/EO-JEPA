#!/bin/bash
#SBATCH --job-name=eoj-gv1-eval
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --exclude=gpu-02,gpu-05,gpu-51,gpu-54,gpu-55
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/gv1-eval-%j.out
# GreenEarthNet-v1 predictions (scripts/gen/eval_gv1.py); resumable. ARGS: --ckpt ... --out ...
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
$PY -u -W ignore scripts/gen/eval_gv1.py ${ARGS:-}
