#!/bin/bash
#SBATCH --job-name=eoj-ablrep
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/ablrep-%j.out
# Downstream input-ablation table with paired bootstrap CIs. Usage: sbatch slurm/ablation_report.sbatch <name>
set -euo pipefail
NEED_GPU=0 source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
$PY -u -W ignore scripts/ablation_report.py --name $1
