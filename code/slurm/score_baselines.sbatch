#!/bin/bash
#SBATCH --job-name=eoj-gen-j6s
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/gen-j6s-%j.out
# J6 scoring (CPU): official GreenEarthNet eval.py on every baseline prediction dir + weather-response suite.
set -euo pipefail
cd /home/diaa.abuhani/eojepa/code
PY=/nfs-stor/diaa.abuhani/eojepa/envs/gen_baselines/bin/python
P=/nfs-stor/diaa.abuhani/eojepa/preds/baselines
for d in $P/*/; do
  m=$(basename $d)
  $PY -u -W ignore scripts/gen/score_gen.py $d /nfs-stor/diaa.abuhani/eojepa/scores/baselines/$m ${SCORE_ARGS:-}
  $PY -u -W ignore scripts/gen/response_suite.py --nc_dir $d --name base_$m --weather weather_era5land
done
mkdir -p results/experiments/scores
for f in /nfs-stor/diaa.abuhani/eojepa/scores/baselines/*/*/summary.json; do
  cp $f results/experiments/scores/base_$(basename $(dirname $(dirname $f)))_$(basename $(dirname $f)).json
done
