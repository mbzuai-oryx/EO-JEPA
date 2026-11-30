#!/bin/bash
#SBATCH --job-name=eoj-smoke-anc
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/smoke-anchor-%j.out
# CPU smoke test of the prior-year anchor path (scripts/smoke_anchor.py).
NEED_GPU=0 source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
OMP_NUM_THREADS=8 $PY -u -W ignore scripts/smoke_anchor.py
