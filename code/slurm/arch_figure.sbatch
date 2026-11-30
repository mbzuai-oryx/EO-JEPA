#!/bin/bash
#SBATCH --job-name=eoj-archfig
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/archfig-%j.out
# Architecture figure: real-data thumbnails (once), then the drawing (paper/make_arch_figure.py).
NEED_GPU=0 source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
[ -f paper/figures/_arch_thumbs.npz ] || $PY -u -W ignore paper/make_arch_thumbs.py
[ -f paper/make_arch_figure.py ] && $PY -u -W ignore paper/make_arch_figure.py
