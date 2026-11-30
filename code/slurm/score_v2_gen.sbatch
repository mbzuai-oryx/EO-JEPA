#!/bin/bash
#SBATCH --job-name=eoj-v2-score
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/v2-score-%j.out
# After B5: NetCDF conversion (forecast ensemble mean + oracle read-out), official GreenEarthNet scoring, and the
# weather-response suite (soil-water split from ERA5-Land). Summaries mirrored to results/experiments/scores/.
set -euo pipefail
cd /home/diaa.abuhani/eojepa/code
PY=/nfs-stor/diaa.abuhani/eojepa/envs/gen_baselines/bin/python
P=/nfs-stor/diaa.abuhani/eojepa/preds
S=/nfs-stor/diaa.abuhani/eojepa/scores
$PY -u scripts/gen/to_netcdf.py --src $P/v2_gen --out $P/v2_gen_nc
$PY -u scripts/gen/to_netcdf.py --src $P/v2_gen --out $P/v2_gen_oracle_nc --key oracle
$PY -u scripts/gen/score_gen.py $P/v2_gen_nc $S/v2_gen
$PY -u scripts/gen/score_gen.py $P/v2_gen_oracle_nc $S/v2_gen_oracle
$PY -u scripts/gen/response_suite.py --src $P/v2_gen --name v2_gen --weather weather_era5land
mkdir -p results/experiments/scores
for d in v2_gen v2_gen_oracle; do for f in $S/$d/*/summary.json; do s=$(basename $(dirname $f)); cp $f results/experiments/scores/${d}_${s}.json; done; done
