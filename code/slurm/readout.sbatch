#!/bin/bash
#SBATCH --job-name=eoj-readout
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --exclude=gpu-05,gpu-51,gpu-54
#SBATCH --requeue
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/readout-%x-%j.out
# Residual pixel read-out on a frozen world model. Usage: sbatch -J <name> slurm/readout.sbatch configs/readout_<name>.yaml
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
$PY -u -W ignore train_decoder.py --config "$1" "${@:2}"
