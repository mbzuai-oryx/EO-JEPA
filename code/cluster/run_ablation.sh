#!/bin/bash
# Encoder-vs-predictor ablation on 2 GPUs (cluster/README.md). Run inside tmux from the code/ folder of the repo:
#   EOJ_ROOT=/path/to/data bash cluster/run_ablation.sh eval      # GPU 1: encoders-only baseline (~1-2 h)
#   EOJ_ROOT=/path/to/data bash cluster/run_ablation.sh train     # GPU 0: predictor from scratch (rerun to resume)
#   EOJ_ROOT=/path/to/data bash cluster/run_ablation.sh eval_scratch   # once training reached 30000 steps
#   EOJ_ROOT=/path/to/data bash cluster/run_ablation.sh eval_long # optional: long-horizon tracks (needs files_long.txt data)
#   EOJ_ROOT=/path/to/data bash cluster/run_ablation.sh score     # official ENS for every prediction set present
set -euo pipefail
: "${EOJ_ROOT:?set EOJ_ROOT}"
export EOJ_ROOT PYTHONWARNINGS=ignore
PY=${PY:-.env/bin/python}
R=$EOJ_ROOT/runs
mkdir -p logs
WORKERS=${WORKERS:-$(( $(nproc) > 16 ? 14 : $(nproc) - 2 ))}

case "${1:-}" in
  eval)        # encoders + decoder, no predictor (latent_persistence) next to the full model and the EO-VAE ceiling;
               # frozen decoder (the aligned decoder was trained on this model's forecasts, which would favour it)
    CUDA_VISIBLE_DEVICES=${GPU:-1} $PY -u eval_hybrid.py --ckpt $R/stage2_ac_hybrid_frozen/best.pt --mode encoders \
      --vae_ckpt $R/eovae_ft/best.pt --name encoders_frozen --workers $WORKERS 2>&1 | tee -a logs/encoders_frozen.log
    ;;
  train)       # identical config, seed and 30000-step schedule; predictor randomly initialised (no V-JEPA 2 /
               # stage-1 weights). Stops at 30000 steps or after BUDGET_H hours; rerunning resumes from last.pt.
    CUDA_VISIBLE_DEVICES=${GPU:-0} $PY -u train_stage2_ac.py --config configs/stage2_ac_hybrid_frozen.yaml \
      model.pred_init=random run.seed=0 run.dir=$R/stage2_ac_hybrid_frozen_scratch run.budget_h=${BUDGET_H:-11} \
      2>&1 | tee -a logs/train_scratch.log
    ;;
  eval_scratch)
    CUDA_VISIBLE_DEVICES=${GPU:-0} $PY -u eval_hybrid.py --ckpt $R/stage2_ac_hybrid_frozen_scratch/best.pt \
      --mode encoders --vae_ckpt $R/eovae_ft/best.pt --name scratch_frozen --workers $WORKERS \
      2>&1 | tee -a logs/scratch_frozen.log
    ;;
  eval_long)   # EN21 long-horizon tracks (chunked 200-/700-day rollout) for the from-scratch predictor
    for b in extreme_long seasonal_long; do
      CUDA_VISIBLE_DEVICES=${GPU:-0} $PY -u eval_long.py --bench $b --ckpt $R/stage2_ac_hybrid_frozen_scratch/best.pt \
        --name scratch_frozen_long --vae_ckpt $R/eovae_ft/best.pt --methods forecast --workers $WORKERS \
        2>&1 | tee -a logs/scratch_frozen_long.log
    done
    ;;
  score)
    for s in extreme_test_split seasonal_test_split; do
      [ -d $EOJ_ROOT/preds/scratch_frozen_long/$s ] || continue
      $PY -u scripts/score_ens.py --split $s --preds $EOJ_ROOT/preds/scratch_frozen_long --methods forecast \
        --workers $(nproc) 2>&1 | grep -v 'it/s\|s/it\|%|' | tee -a logs/score_scratch_frozen_long.log
    done
    for n in encoders_frozen scratch_frozen; do
      [ -d $EOJ_ROOT/preds/$n ] || continue
      for s in iid_test_split ood_test_split; do
        $PY -u scripts/score_ens.py --split $s --preds $EOJ_ROOT/preds/$n \
          --methods forecast latent_persistence vae_oracle persistence --workers $(nproc) 2>&1 \
          | grep -v 'it/s\|s/it\|%|' | tee -a logs/score_$n.log
      done
    done
    ;;
  *) echo "usage: $0 eval|train|eval_scratch|eval_long|score"; exit 1 ;;
esac
