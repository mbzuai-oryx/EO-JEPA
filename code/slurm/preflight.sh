# Sourced by every job. Exit 75 (EX_TEMPFAIL) on a bad node so the job can be requeued elsewhere.
PY=/home/diaa.abuhani/predictive_jepa_streaming_pilot/.env/bin/python
cd /home/diaa.abuhani/eojepa/code
head -c 1 /nfs-stor/diaa.abuhani/eojepa/data/earthnet2021/.done/train_159.tar.gz >/dev/null 2>&1 \
  || ls /nfs-stor/diaa.abuhani/eojepa/data/earthnet2021 >/dev/null \
  || { echo "PREFLIGHT FAIL: /nfs-stor not readable on $(hostname)"; exit 75; }
if [ "${NEED_GPU:-1}" = 1 ]; then
  $PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" \
    || { echo "PREFLIGHT FAIL: no working CUDA on $(hostname)"; exit 75; }
fi
echo "host=$(hostname) job=${SLURM_JOB_ID:-} start=$(date -Is)"
