#!/bin/bash
#SBATCH --job-name=eoj-tessera
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/tessera-%j.out
# Stream Tessera v1 tiles and pool each EN21 cube's footprint to the 16x16 token grid (previous year).
set -euo pipefail
NEED_GPU=0 source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
$PY -u -W ignore scripts/extract_tessera.py --workers 64 "$@"
