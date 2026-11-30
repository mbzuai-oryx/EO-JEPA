#!/bin/bash
#SBATCH --job-name=eoj-dl-en21
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=72:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/dl-en21-%j.out
set -euo pipefail
head -c 1 /nfs-stor/diaa.abuhani/geojepa/data/GreenEarthNet/norm_stats.json >/dev/null \
  || { echo "PREFLIGHT FAIL: /l not readable on $(hostname)"; exit 75; }
/home/diaa.abuhani/geojepa/.venv/bin/python -u /home/diaa.abuhani/eojepa/code/scripts/download_earthnet2021.py --workers 6
