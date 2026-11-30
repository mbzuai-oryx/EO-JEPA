#!/bin/bash
#SBATCH --job-name=eoj-rescore
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/rescore-%j.out
# Re-score all saved predictions without the cubes the leakage audit flags (scripts/rescore_clean.py).
set -euo pipefail
cd /home/diaa.abuhani/eojepa/code
/nfs-stor/diaa.abuhani/eojepa/envs/gen_baselines/bin/python -u scripts/rescore_clean.py
