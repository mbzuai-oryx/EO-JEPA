#!/bin/bash
#SBATCH --job-name=eoj-gen-env
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/home/diaa.abuhani/eojepa/logs/gen-env-%j.out
# Environment for the released GreenEarthNet baselines (Contextformer, ConvLSTM, PredRNN, SimVP; earthnet-models-pytorch
# v0.1.0 as pinned in github.com/vitusbenson/greenearthnet README) and the official eval.py scorer.
set -euo pipefail
ENV=/nfs-stor/diaa.abuhani/eojepa/envs/gen_baselines
source /apps/local/anaconda3/etc/profile.d/conda.sh
[ -x $ENV/bin/python ] || conda create -y -p $ENV python=3.10
P=$ENV/bin/pip
$P install -q "pip<24.1"   # pytorch-lightning 1.7.7 has metadata that pip >= 24.1 rejects
$P install -q Cython wheel setuptools   # some pinned deps build from sdist
$P install -q torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
# Pinned to the late-2022 stack the README's conda recipe resolves to (unpinned pip hits ResolutionTooDeep).
$P install -q --prefer-binary pytorch-lightning==1.7.7 torchmetrics==0.7.3 numpy==1.23.5 pandas==1.5.3 \
  xarray==2022.12.0 netCDF4==1.6.2 h5netcdf==1.1.0 "dask[dataframe]==2022.12.1" scipy==1.9.3 statsmodels==0.13.5 \
  pyarrow==10.0.1 segmentation-models-pytorch==0.3.3 timm==0.9.2 albumentations==1.3.0 "opencv-python-headless<4.9" \
  tensorboard==2.11.2 "protobuf<4" "setuptools<70" zarr==2.13.3 matplotlib==3.6.3 scikit-image==0.19.3 tqdm
$P install -q --prefer-binary pyproj==3.4.1 requests fire==0.5.0 s3fs==2022.11.0 huggingface_hub==0.20.3   # hub: Contextformer PVT weights
$P install -q --prefer-binary --no-deps earthnet
$P install -q --no-deps git+https://github.com/earthnet2021/earthnet-models-pytorch.git@v0.1.0
$ENV/bin/python -c "import torch, pytorch_lightning, earthnet_models_pytorch, xarray, dask.dataframe, statsmodels; print('env ok', torch.__version__, pytorch_lightning.__version__)"
