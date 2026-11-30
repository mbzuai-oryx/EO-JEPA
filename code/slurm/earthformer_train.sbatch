#!/bin/bash
#SBATCH --job-name=eoj-efm-train
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --exclude=gpu-05,gpu-51,gpu-54
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/efm-train-%j.out
# Paper revision: retrain Earthformer on EN21 with its released recipe (scripts/train_earthformer_en21.py).
# MODE=bench: throughput + validation-cost test (~0.5 GPU-h), writes nothing but log.jsonl under .../earthformer_bench.
# MODE=train: full run; resumable from last.pt, stops at budget_h (< --time) so chained resubmits continue it.
set -euo pipefail
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
export PYTHONPATH=/nfs-stor/diaa.abuhani/eojepa/pylib_eovae:${PYTHONPATH:-}
OUT=/nfs-stor/diaa.abuhani/eojepa/experiments
if [ "${MODE:-bench}" = bench ]; then
  $PY -u -W ignore scripts/train_earthformer_en21.py --out $OUT/earthformer_bench --bench_steps 60 --val_limit 8
else
  $PY -u -W ignore scripts/train_earthformer_en21.py --out $OUT/earthformer_repro --budget_h 22.5 --max_gpu_h 115
fi
