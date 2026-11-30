#!/bin/bash
#SBATCH --job-name=eoj-pastis
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=16:00:00
#SBATCH --exclude=gpu-05,gpu-51,gpu-54
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/pastis-%j.out
# PASTIS early-season crop mapping for one or more world models, in sequence (one GPU job for all, to stay
# under the 4-queued-GPU-jobs limit). Usage: sbatch slurm/eval_pastis.sbatch <run> [<run> ...] [-- extra args]
# where <run> is a directory under runs/ holding best.pt.
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
RUNS=(); while [[ $# -gt 0 && $1 != "--" ]]; do RUNS+=("$1"); shift; done; [[ ${1:-} == "--" ]] && shift
for r in "${RUNS[@]}"; do
  $PY -u -W ignore eval_pastis.py --ckpt /nfs-stor/diaa.abuhani/eojepa/runs/$r/best.pt --name $r --workers 14 "$@"
done
