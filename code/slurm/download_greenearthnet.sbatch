#!/bin/bash
#SBATCH --job-name=eoj-gen-dl
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/gen-dl-%j.out
# Phase A1: GreenEarthNet (≈154 GB) + released baseline weights to /nfs-stor/diaa.abuhani/eojepa/data. Resumable.
set -euo pipefail
cd /home/diaa.abuhani/eojepa/code
/home/diaa.abuhani/greenearthnet/.venv/bin/python -u scripts/gen/download_greenearthnet.py
