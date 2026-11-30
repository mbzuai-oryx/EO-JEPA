#!/bin/bash
#SBATCH --job-name=eoj-leakage
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=16:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/leakage-%j.out
# Train/test leakage audit (scripts/leakage_check.py): footprints, dates, perceptual hashes, verification.
set -euo pipefail
cd /home/diaa.abuhani/eojepa/code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
PY=/nfs-stor/diaa.abuhani/eojepa/envs/gen_baselines/bin/python
$PY -u scripts/leakage_check.py index --out /nfs-stor/diaa.abuhani/eojepa/leakage --workers 32
$PY -u scripts/leakage_check.py compare --out /nfs-stor/diaa.abuhani/eojepa/leakage
mkdir -p results/experiments/leakage && cp /nfs-stor/diaa.abuhani/eojepa/leakage/report.json results/experiments/leakage/
