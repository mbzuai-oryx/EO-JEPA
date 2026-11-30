#!/bin/bash
#SBATCH --job-name=eoj-figures
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/figures-%j.out
# Regenerate paper figures/tables from the final scores (paper/make_*.py).
NEED_GPU=0 source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
for s in paper/make_long_figures.py paper/make_method_figure.py paper/make_arch_figure.py paper/make_modes_figures.py paper/make_bench_tables.py; do
  [ -f $s ] && { echo "=== $s"; $PY -u -W ignore $s || echo "=== FAILED $s"; }
done
