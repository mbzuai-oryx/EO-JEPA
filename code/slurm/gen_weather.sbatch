#!/bin/bash
#SBATCH --job-name=eoj-gen-wx
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/gen-wx-%j.out
# A2b: per-cube ERA5 daily windows + step forcing + training stats (scripts/gen/build_gen_weather.py).
set -euo pipefail
cd /home/diaa.abuhani/eojepa/code
/home/diaa.abuhani/predictive_jepa_streaming_pilot/.env/bin/python -u scripts/gen/build_gen_weather.py ${ARGS:-}
