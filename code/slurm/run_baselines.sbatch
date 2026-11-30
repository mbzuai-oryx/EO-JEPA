#!/bin/bash
#SBATCH --job-name=eoj-gen-j6
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --exclude=gpu-02,gpu-05,gpu-51,gpu-54,gpu-55
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/gen-j6-%j.out
# J6: released GreenEarthNet baselines on the test tracks (scripts/gen/run_baselines.py); inference only.
# Resumable: finished (model, track) pairs are skipped.
set -euo pipefail
cd /home/diaa.abuhani/eojepa/code
PY=/nfs-stor/diaa.abuhani/eojepa/envs/gen_baselines/bin/python
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"
$PY -u -W ignore scripts/gen/run_baselines.py ${ARGS:-}
# scoring on CPU: slurm/score_baselines.sbatch (afterok this job); SCORE=1 scores here instead (smoke tests)
[ "${SCORE:-0}" = 1 ] && sbatch --wait --export=ALL slurm/score_baselines.sbatch || true
