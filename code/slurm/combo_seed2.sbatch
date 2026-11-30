#!/bin/bash
#SBATCH --job-name=eoj-hyb-s2
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=22:00:00
#SBATCH --exclude=gpu-05,gpu-51,gpu-54,gpu-55
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/combo-seed2-%j.out
# Seed 2 of the hybrid world model: resume training (runs/stage2_ac_hybrid_frozen_s2/last.pt; budget capped so the
# evaluation fits), then the seed evaluation of slurm/seed_eval.sbatch (EN21 predictions, EO-WM benchmarks, PASTIS).
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
R=/nfs-stor/diaa.abuhani/eojepa/runs
step() { echo "=== STEP $1 $(date -Is)"; shift; "$@" || echo "=== STEP FAILED (exit $?)"; }
step "train" $PY -u train_stage2_ac.py --config configs/stage2_ac_hybrid_frozen.yaml run.seed=2 \
     run.dir=$R/stage2_ac_hybrid_frozen_s2 run.budget_h=12
step "eval hybrid" $PY -u -W ignore eval_hybrid.py --ckpt $R/stage2_ac_hybrid_frozen_s2/best.pt --mode tradeoff \
     --only forecast --vae_ckpt $R/decoder_align/best.pt --name ens_hybrid_aligned_s2 --workers 14
step "pastis" $PY -u -W ignore eval_pastis.py --ckpt $R/stage2_ac_hybrid_frozen_s2/best.pt \
     --name stage2_ac_hybrid_frozen_s2 --workers 14
echo "=== ALL DONE $(date -Is)"
