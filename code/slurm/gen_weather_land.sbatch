#!/bin/bash
#SBATCH --job-name=eoj-gen-wxl
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/gen-wxl-%j.out
# ERA5-Land per-cube forcing (scripts/gen/build_gen_weather_land.py) + the real-data check on gen/weather_era5land.
set -euo pipefail
cd /home/diaa.abuhani/eojepa/code
PY=/home/diaa.abuhani/predictive_jepa_streaming_pilot/.env/bin/python
$PY -u scripts/gen/build_gen_weather_land.py
$PY -u scripts/gen/check_gen_data.py weather_era5land
