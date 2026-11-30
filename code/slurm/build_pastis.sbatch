#!/bin/bash
#SBATCH --job-name=eoj-pastis-build
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/pastis-build-%j.out
# PASTIS side inputs: --static (lat/lon, Copernicus DEM) and/or --era START (ERA5-only drivers per patch).
set -euo pipefail
NEED_GPU=0 source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
$PY -u -W ignore scripts/build_pastis.py --workers 16 "$@"
