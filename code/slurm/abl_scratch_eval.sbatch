#!/bin/bash
#SBATCH --job-name=eoj-abl-scr2
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --exclude=gpu-05,gpu-51,gpu-54,gpu-55
#SBATCH --time=24:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/abl-scratch-eval-%j.out
# Part 3: finish training to 30000 steps (no-op if done), then evaluate the from-scratch predictor exactly like the
# V-JEPA-initialised frozen-decoder model: EO-WM benchmarks + EN21 IID/OOD, and the EN21 long-horizon tracks.
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
R=/nfs-stor/diaa.abuhani/eojepa/runs
CK=$R/stage2_ac_hybrid_frozen_scratch/best.pt; FT=$R/eovae_ft/best.pt
step() { echo "=== STEP $1 $(date -Is)"; shift; "$@" || echo "=== STEP FAILED (exit $?)"; }
step "train (resume)" $PY -u train_stage2_ac.py --config configs/stage2_ac_hybrid_frozen.yaml model.pred_init=random \
     run.seed=0 run.dir=$R/stage2_ac_hybrid_frozen_scratch run.budget_h=7
step "benches + EN21" $PY -u -W ignore eval_hybrid.py --ckpt $CK --mode encoders --vae_ckpt $FT \
     --name scratch_frozen --workers 14
for b in extreme_long seasonal_long; do
  step "long $b" $PY -u -W ignore eval_long.py --bench $b --ckpt $CK --name scratch_frozen_long --vae_ckpt $FT \
       --methods forecast --workers 14
done
echo "=== ALL DONE $(date -Is)"
