#!/bin/bash
#SBATCH --job-name=eoj-era5
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=72:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/era5-%j.out
# Phase A2: ERA5 hourly single levels -> 18 daily fields over Europe, 2016-10 .. 2022-12 (scripts/gen/download_era5_daily.py).
# ARGS="--only 2017-07" for a one-month test. Resumable.
set -euo pipefail
cd /home/diaa.abuhani/eojepa/code
/home/diaa.abuhani/predictive_jepa_streaming_pilot/.env/bin/python -u scripts/gen/download_era5_daily.py ${ARGS:-}
