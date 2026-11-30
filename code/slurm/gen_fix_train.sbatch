#!/bin/bash
#SBATCH --job-name=eoj-gen-fix
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/gen-fix-%j.out
# 2026-10-17 time-units fix: re-derive meta start dates (all splits), rebuild train weather + stats, then a
# real-data loading check (scripts/gen/check_gen_data.py) before the B3 smoke run.
set -euo pipefail
cd /home/diaa.abuhani/eojepa/code
PY=/home/diaa.abuhani/predictive_jepa_streaming_pilot/.env/bin/python
$PY -u scripts/gen/fix_meta_start.py
$PY -u scripts/gen/build_gen_weather.py --splits train
$PY -u scripts/gen/check_gen_data.py
