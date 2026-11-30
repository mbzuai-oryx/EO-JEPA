#!/bin/bash
#SBATCH --job-name=eoj-anchor-sub
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/anchor-submit-%j.out
# Submits slurm/stage2_anchor.sbatch once the cscc-gpu-qos submit cap (4) has room. Started with
# --dependency=afterany:<job>?afterany:<job>... on our queued GPU jobs (any one ending frees a slot); if the slot was
# taken in the meantime it re-queues itself on the GPU jobs still queued. No polling, no idle allocation.
cd /home/diaa.abuhani/eojepa/code
if out=$(sbatch slurm/stage2_anchor.sbatch 2>&1); then
  echo "$(date -Is) $out" | tee -a logs/.anchor_train_submit; exit 0
fi
echo "$(date -Is) cap still full: $out"
dep=$(squeue -u $USER -h -q cscc-gpu-qos -o %i | sed 's/^/afterany:/' | paste -sd'?')
[ -n "$dep" ] && sbatch --dependency="$dep" slurm/submit_anchor_train.sbatch
