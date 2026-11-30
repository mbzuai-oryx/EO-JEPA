#!/bin/bash
#SBATCH --job-name=eoj-era5l-build
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/era5land-build-%j.out
# Daily ERA5-Land drivers per EN21 cube (90 antecedent + 150 days, 7 channels, 10x10 at 10.24 km).
set -euo pipefail
NEED_GPU=0 source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
$PY -u -W ignore scripts/build_era5land.py --workers 32 "$@"
