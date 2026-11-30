#!/bin/bash
#SBATCH --job-name=eoj-long
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=16:00:00
#SBATCH --exclude=gpu-05,gpu-51,gpu-54,gpu-55
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/long-%j.out
# Official EN21 long-horizon tracks (chunked rollout of the hybrid world model): extreme (40 frames), then seasonal
# (140 frames). Writes toolkit-format predictions; scoring: slurm/score_long.sbatch.
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
for b in ${BENCHES:-extreme_long seasonal_long}; do
  $PY -u -W ignore eval_long.py --bench $b --workers 14 "$@"
done
