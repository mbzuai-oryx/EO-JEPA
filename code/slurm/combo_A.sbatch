#!/bin/bash
#SBATCH --job-name=eoj-comboA
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --exclude=gpu-05,gpu-51,gpu-54,gpu-55
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/comboA-%j.out
# Combined GPU job (submit limit): (1) aligned-decoder long-horizon tracks, (2) operating modes on the EO-WM benchmarks
# (forecast / response / Tessera dial), (3) operating modes on EN21 IID/OOD. Steps are independent: a failure is logged
# and the next step still runs.
source /home/diaa.abuhani/eojepa/code/slurm/preflight.sh
R=/nfs-stor/diaa.abuhani/eojepa
CK=$R/runs/stage2_ac_hybrid_frozen/best.pt; ALN=$R/runs/decoder_align/best.pt; FT=$R/runs/eovae_ft/best.pt
step() { echo "=== STEP $1 $(date -Is)"; shift; "$@" || echo "=== STEP FAILED (exit $?)"; }
for b in extreme_long seasonal_long; do
  step "1-$b aligned long" $PY -u -W ignore eval_long.py --bench $b --name hybrid_aligned_long --vae_ckpt $ALN \
       --enc_vae_ckpt $FT --methods --guide 1 0 --no_persistence --workers 14
done
step "2 modes benches" $PY -u -W ignore eval_hybrid.py --ckpt $CK --vae_ckpt $ALN --name modes_hybrid_aligned \
     --mode modes --benches extreme seasonal --splits --workers 14
step "3 modes EN21" $PY -u -W ignore eval_hybrid.py --ckpt $CK --vae_ckpt $ALN --name modes_hybrid_aligned \
     --mode modes --benches --splits iid_test_split ood_test_split --only forecast response persistence --workers 14
echo "=== ALL DONE $(date -Is)"
