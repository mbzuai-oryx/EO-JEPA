#!/bin/bash
#SBATCH --job-name=eoj-gen-bw
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/gen-bw-%j.out
# Released GreenEarthNet baseline weights (Zenodo 10793870, MIT): file list + md5 from the Zenodo API, download,
# verify, unzip to /nfs-stor/diaa.abuhani/eojepa/weights/greenearthnet/.
set -euo pipefail
OUT=/nfs-stor/diaa.abuhani/eojepa/weights/greenearthnet
mkdir -p $OUT && cd $OUT
curl -sfL https://zenodo.org/api/records/10793870 -o record.json
python3 - <<'PY' > files.tsv
import json
r = json.load(open("record.json"))
for f in r["files"]:
    print(f["key"], f["links"]["self"], f["checksum"].split(":")[-1], f["size"], sep="\t")
PY
cat files.tsv
while IFS=$'\t' read -r key url md5 size; do
  [ -f "$key" ] && [ "$(md5sum "$key" | cut -d' ' -f1)" = "$md5" ] && { echo "$key ok (cached)"; continue; }
  curl -sfL --retry 5 -C - -o "$key" "$url" || curl -sfL --retry 5 -o "$key" "$url"
  got=$(md5sum "$key" | cut -d' ' -f1)
  [ "$got" = "$md5" ] || { echo "$key md5 mismatch $got != $md5"; exit 1; }
  echo "$key ok $(du -h "$key" | cut -f1)"
done < files.tsv
for z in *.zip; do unzip -oq "$z" && echo "unzipped $z"; done
find . -name "*.ckpt" | sort | head -60
