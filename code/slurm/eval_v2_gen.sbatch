#!/bin/bash
#SBATCH --job-name=eoj-v2-eval
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --exclude=gpu-02,gpu-05,gpu-51,gpu-54,gpu-55
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/v2-eval-%j.out
# B4 (ARGS="--train_head") / B5 (ARGS="--predict --members 8") for the v2 run (scripts/gen/eval_v2_gen.py).
# --predict skips cubes already written, so a resubmit resumes after a timeout.
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
$PY -u -W ignore scripts/gen/eval_v2_gen.py ${ARGS}
