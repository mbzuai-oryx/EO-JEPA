#!/bin/bash
#SBATCH --job-name=eoj-audit
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=1:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/results/experiments/audit/audit-%j.out
set -euo pipefail
NEED_GPU=0 source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
$PY -u -W ignore scripts/data_audit.py
