#!/bin/bash
#SBATCH --job-name=eoj-stats
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/stats-%j.out
set -euo pipefail
NEED_GPU=0 source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
$PY -u scripts/build_stats.py --workers 32 "$@"
