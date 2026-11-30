#!/bin/bash
#SBATCH --job-name=eoj-era5l-dl
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=72:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/era5land-dl-%j.out
# ERA5-Land monthly downloads (00/06/12/18 UTC) over the EN21 region. Resumable: finished months are skipped.
set -euo pipefail
NEED_GPU=0 source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
$PY -u scripts/download_era5land.py "$@"
