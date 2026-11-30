#!/bin/bash
#SBATCH --job-name=eoj-abl-scr1
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --exclude=gpu-05,gpu-51,gpu-54,gpu-55
#SBATCH --time=24:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/abl-scratch-train-%j.out
# Encoder-vs-predictor ablation, part 2: identical config / seed / 30000-step schedule, predictor randomly initialised
# (model.pred_init=random: no V-JEPA 2 / stage-1 weights). Resumable; part 3 finishes the remaining steps.
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
R=/nfs-stor/diaa.abuhani/eojepa/runs
$PY -u train_stage2_ac.py --config configs/stage2_ac_hybrid_frozen.yaml model.pred_init=random run.seed=0 \
     run.dir=$R/stage2_ac_hybrid_frozen_scratch run.budget_h=23.5
