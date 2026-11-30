#!/bin/bash
# One-time setup on another GPU cluster (see cluster/README.md). Run from the code/ folder of the repo:
#   EOJ_ROOT=/path/to/data bash cluster/setup.sh
# Rewrites the CSCC absolute paths in code and configs to this cluster, creates the Python env.
set -euo pipefail
: "${EOJ_ROOT:?set EOJ_ROOT to the directory the data was copied into}"
REPO=$(pwd)                  # the code/ folder
ROOT=$(dirname "$REPO")      # the repository root (results/, logs/)
[ -f train_stage2_ac.py ] || { echo "run from the code/ folder of the repo"; exit 1; }
EOJ_ROOT=${EOJ_ROOT%/}

# 1. paths in code / configs (paths inside checkpoints are remapped at load time via $EOJ_ROOT, paths.py)
grep -rlE "/nfs-stor/diaa.abuhani/eojepa|/home/diaa.abuhani/eojepa|/home/diaa.abuhani/geojepa/_diag/en/earthnet-0.3.11" \
    --include=*.py --include=*.yaml --include=*.sh . | grep -v "^./cluster/" | while read -r f; do
  sed -i -e "s#/home/diaa.abuhani/geojepa/_diag/en/earthnet-0.3.11#$EOJ_ROOT/third_party/earthnet-0.3.11#g" \
         -e "s#/nfs-stor/diaa.abuhani/eojepa#$EOJ_ROOT#g" \
         -e "s#/home/diaa.abuhani/eojepa/code#$REPO#g" \
         -e "s#/home/diaa.abuhani/eojepa#$ROOT#g" "$f"
done
echo "paths rewritten to $EOJ_ROOT (data), $REPO (code) and $ROOT (repo)"

# 2. Python 3.11 env (CSCC used torch 2.7.1+cu118; any CUDA 11.8+ driver works)
if [ ! -x .env/bin/python ]; then
  python3.11 -m venv .env
  .env/bin/pip install -q --upgrade pip
  .env/bin/pip install -q -r cluster/requirements_full.txt --extra-index-url https://download.pytorch.org/whl/cu118
fi
.env/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count(), 'GPUs')"

# 3. sanity: every file the evaluation needs is present
miss=0
while read -r p; do [ -e "$EOJ_ROOT/$p" ] || { echo "missing: $p"; miss=1; }; done < cluster/files_eval.txt
[ -d "$EOJ_ROOT/third_party/earthnet-0.3.11" ] || { echo "missing: third_party/earthnet-0.3.11"; miss=1; }
[ $miss = 0 ] && echo "evaluation inputs complete" || echo "evaluation inputs INCOMPLETE (see above)"
