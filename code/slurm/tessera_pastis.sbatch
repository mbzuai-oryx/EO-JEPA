#!/bin/bash
#SBATCH --job-name=eoj-tespastis
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=2:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/tespastis-%j.out
set -euo pipefail
NEED_GPU=0 source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
$PY -u -W ignore scripts/extract_tessera_pastis.py --workers 16 "$@"
