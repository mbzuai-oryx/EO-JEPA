#!/bin/bash
#SBATCH --job-name=eoj-migrate
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/migrate-%j.out
# /l goes offline 2026-10-21: copy /nfs-stor/diaa.abuhani -> /nfs-stor/diaa.abuhani (same layout), active pipeline
# first, 6 rsyncs in parallel. Resumable (rsync -a skips identical files). Nothing on /l is deleted.
set -uo pipefail
SRC=/nfs-stor/diaa.abuhani; DST=/nfs-stor/diaa.abuhani
mkdir -p $DST/eojepa
cd $SRC/eojepa
# priority order: code deps + envs + weights + checkpoints + stats, then the active data, then everything else
ORDER="pylib pylib_eovae envs weights eo-vae third_party stats stats_smoke runs era5 era5land tessera gen experiments scores eval vae_latents pastis forecast_tokens data preds backup _lit _smoke_dec"
EXTRA=$(ls -A | grep -vxF -f <(echo $ORDER | tr ' ' '\n'))
echo "$(date -Is) start; extra: $EXTRA"
printf "%s\n" $ORDER $EXTRA | xargs -P 6 -I{} bash -c 't=$(date +%s); rsync -a "{}" '"$DST"'/eojepa/ && echo "$(date -Is) done eojepa/{} $(( ($(date +%s)-t)/60 )) min" || echo "$(date -Is) FAILED eojepa/{}"'
cd $SRC
for d in $(ls -A | grep -vx eojepa); do
  t=$(date +%s); rsync -a "$d" $DST/ && echo "$(date -Is) done $d $(( ($(date +%s)-t)/60 )) min" || echo "$(date -Is) FAILED $d"
done
echo "$(date -Is) all done"
