#!/bin/bash
#SBATCH --job-name=eoj-anchor-tr
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --exclude=gpu-05,gpu-51,gpu-54,gpu-55,gpu-06,gpu-01,gpu-08
#SBATCH --time=24:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/anchor-train-%j.out
# Prior-year anchor model (configs/stage2_ac_hybrid_anchor.yaml): scratch predictor, EO-VAE head predicts the departure
# from the same window's same-season observation in another year. Seed 0, 30000 steps (~16 h on CSCC); resumable.
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
$PY -u train_stage2_ac.py --config configs/stage2_ac_hybrid_anchor.yaml run.seed=0 run.budget_h=23.5
