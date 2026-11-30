<div align="center">

# EO-JEPA: Learning Long-Horizon Dynamics of Earth Observation

**Diaa Addeen Abuhani**<sup>1,2</sup> · **Mohamed Atef Abouelhadid**<sup>1</sup> · **Muhammad Akhtar Munir**<sup>1</sup> · **Hiyam Debary**<sup>3</sup> · **Fahad Shahbaz Khan**<sup>1,4</sup> · **Salman Khan**<sup>1,5,\*</sup>

<sup>1</sup>MBZUAI · <sup>2</sup>MIT · <sup>3</sup>IBM · <sup>4</sup>Linköping University · <sup>5</sup>Australian National University
<br><sup>\*</sup>Corresponding author

[![Project page](https://img.shields.io/badge/Project-Page-1a6599?style=flat-square)](https://diaa340.github.io/EO-JEPA/)
[![Paper](https://img.shields.io/badge/arXiv-coming%20soon-b31b1b?style=flat-square)](#citation)
[![Model](https://img.shields.io/badge/Model-Hugging%20Face-ffcc4d?style=flat-square)](https://huggingface.co/Diaa241/EO-JEPA)
[![Cite](https://img.shields.io/badge/Cite-BibTeX-3a8f5c?style=flat-square)](#citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-5b8bc7?style=flat-square)](LICENSE)

**Website: [diaa340.github.io/EO-JEPA](https://diaa340.github.io/EO-JEPA/)** · [Demo video](https://diaa340.github.io/EO-JEPA/#demo) · [Results](https://diaa340.github.io/EO-JEPA/#results) · [Findings](https://diaa340.github.io/EO-JEPA/#findings) · [Model on Hugging Face](https://huggingface.co/Diaa241/EO-JEPA)

<img src="docs/assets/figures/fig_hook.png" alt="Seasonal pair-difference correlation against Extreme Summer ENS: EO-JEPA reaches twice the correlation of prior models and the highest ENS." width="70%">

</div>

## TL;DR

EO-JEPA forecasts Sentinel-2 imagery as an **action-conditioned latent world model**: daily ERA5-Land weather is the
action, the land surface is a latent state, and the rollout stays **entirely in latent space**, with pixels decoded only
at the output. On EarthNet2021 and the EO-WM benchmarks:

| | |
|---|---|
| **+4.4** | ENS points over the best learned model on the 700-day Seasonal track (0.263 vs. 0.219) |
| **+0.8** | ENS points on the 200-day Extreme track, through the 2018 drought (0.282 vs. 0.274) |
| **+1.7** | ENS points on Extreme Summer (0.271 vs. 0.254 for EO-WM and Earthformer) |
| **2×** | EO-WM's correlation between predicted and observed year-to-year change (PDC 0.587 vs. 0.294) |
| **25M** | trained predictor parameters; the DOFA and EO-VAE encoders stay frozen |

Withholding the weather lowers the pair-difference correlation from 0.587 to 0.432 but the EarthNet2021 score by less
than a point: accuracy metrics alone cannot show whether a forecaster responds to weather. At the standard 100-day
horizon EO-JEPA stays below Earthformer (IID 0.329 vs. 0.343).

**Project page:** <https://diaa340.github.io/EO-JEPA/>: results tables, findings and forecast figures.

## How it works

<p align="center">
  <img src="docs/assets/figures/fig_arch.png" alt="EO-JEPA architecture: frozen DOFA and EO-VAE encoders, ERA5-Land weather encoder, Tessera context, block-causal predictor with two heads, EO-VAE decoder and chunked long-horizon rollout." width="100%">
</p>

- **State:** per 10-day step, $s_k=(z_k, v_k)$: frozen DOFA ViT-B/16 features (blocks 4/8/12, 2304-d per patch) and
  frozen EO-VAE tokens (2 × 128-d per patch) on a 16 × 16 patch grid. Cloudy patches become a learned `[CLD]` token.
- **Action:** $a_k = g_\phi(w)$, 15 daily ERA5-Land variables with 90 antecedent days, one token per step.
- **Context:** previous-year Tessera embeddings (no forecast-period information), elevation and date.
- **Predictor:** $f_\theta$, the V-JEPA 2-AC architecture (12 blocks, width 384, 25M parameters) with block-causal
  attention, trained with an $\ell_1$ loss on cloud-free tokens, teacher forcing and rollout passes (2 → 3 → 4).
- **Decoding:** only $\hat v$ is decoded, by the EO-VAE decoder, frozen or aligned to the predictor's training-split
  forecasts. Long horizons chain 100-day chunks, each starting from the previous chunk's predicted states.

## Repository layout

```
README.md, LICENSE, CITATION.cff, THIRD_PARTY.md
code/       everything runnable; run all commands from here
docs/       project page (GitHub Pages) and the figures used in this README
results/    result summaries and the experiment log (results/experiments/LOG.md)
```

| Folder in `code/` | Contents |
|---|---|
| `models/` | DOFA and EO-VAE encoders, the action-conditioned predictor (`predictor_ac.py`), the world-model interface |
| `data/` | EarthNet2021 dataset, weather, Tessera and anchor loading |
| `eval/` | Benchmark windows and metrics (EO-WM metric code is fetched, not redistributed) |
| `scripts/` | Data preparation, weight download, official ENS scoring, leakage audits |
| `configs/` | Training configs; the paper model is `stage2_ac_hybrid_frozen.yaml` |
| `slurm/` | Job scripts used for the paper |
| `cluster/` | Setup for a new machine (`setup.sh`) and the file lists of the data root |
| `paper/` | Figure and table scripts |
| `*.py` | Entry points: `train_*.py`, `eval_hybrid.py`, `eval_long.py`, `predict_en21.py` |

Data, model weights, run outputs and logs are not in the repository. They live under a data root, `$EOJ_ROOT`.

## Setup

```bash
git clone https://github.com/Diaa340/EO-JEPA && cd EO-JEPA/code
export EOJ_ROOT=/path/to/data
EOJ_ROOT=$EOJ_ROOT bash cluster/setup.sh   # rewrites the absolute paths in code/configs, creates code/.env (Python 3.11)
.env/bin/python scripts/download_weights.py --root $EOJ_ROOT
```

All commands below run from `code/`. The code was developed on a Slurm cluster with absolute data paths;
`cluster/setup.sh` rewrites them to `$EOJ_ROOT`
and paths stored inside checkpoints are remapped at load time (`paths.py`). One A100 (40 GB) runs every stage.

`download_weights.py` places the released weights where the code expects them:

| Path under `$EOJ_ROOT` | Source |
|---|---|
| `runs/stage2_ac_hybrid_frozen/best.pt` | EO-JEPA predictor (`Diaa241/EO-JEPA`) |
| `runs/decoder_align/best.pt` | EO-VAE with aligned decoder (`Diaa241/EO-JEPA`) |
| `runs/eovae_ft/best.pt` | EO-VAE fine-tuned on EarthNet2021, frozen decoder (`Diaa241/EO-JEPA`) |
| `weights/dofa/DOFA_ViT_base_e100.pth` | `earthflow/DOFA` (CC-BY-4.0) |
| `weights/eo-vae/` | `nilsleh/eo-vae` (Apache-2.0) |

## Data

| Step | Script | Output under `$EOJ_ROOT` |
|---|---|---|
| EarthNet2021 minicubes (~483 GB) | `scripts/download_earthnet2021.py` | `data/earthnet2021/` |
| Band / DEM statistics, cached features | `scripts/build_stats.py` | `stats/` |
| ERA5-Land (needs a CDS account) | `scripts/download_era5land.py`, then `scripts/build_era5land.py` | `era5land/` |
| Tessera v1, previous year | `scripts/extract_tessera.py` | `tessera/` |
| EO-VAE tokens of every frame | `scripts/encode_vae_latents.py` | `vae_latents/ft/` |
| EO-WM benchmarks (not redistributed) | `bash scripts/fetch_eowm.sh` | `benchmark_csv/`, `eval/eowm_*_metrics.py` |

The official ENS uses the EarthNet toolkit 0.3.11 (`scripts/score_ens.py`).

## Usage

**Use the trained model.** The weights are on Hugging Face ([model card](https://huggingface.co/Diaa241/EO-JEPA));
`scripts/download_weights.py` places them where the code expects them.

```python
from models.world_model import WorldModel

wm = WorldModel.load(f"{EOJ_ROOT}/runs/stage2_ac_hybrid_frozen/best.pt", "cuda")   # EO-JEPA predictor + frozen DOFA
```

To reproduce the paper, run everything from `code/`.

**Evaluate**

```bash
PY=.env/bin/python; R=$EOJ_ROOT/runs
# EO-WM Extreme Summer + Seasonal pairs, and EarthNet2021 IID/OOD predictions
$PY eval_hybrid.py --ckpt $R/stage2_ac_hybrid_frozen/best.pt --vae_ckpt $R/decoder_align/best.pt --name eojepa
$PY scripts/score_ens.py --split iid_test_split --preds $EOJ_ROOT/preds/eojepa --methods forecast persistence
# 200- and 700-day tracks (chunked rollout)
for b in extreme_long seasonal_long; do
  $PY eval_long.py --bench $b --ckpt $R/stage2_ac_hybrid_frozen/best.pt --vae_ckpt $R/decoder_align/best.pt \
      --enc_vae_ckpt $R/eovae_ft/best.pt --name eojepa_long --methods forecast
done
$PY scripts/score_ens.py --split seasonal_test_split --preds $EOJ_ROOT/preds/eojepa_long --methods forecast
```

`eval_hybrid.py --mode` selects the controls (`ablation`: each input withheld; `tradeoff`: weather guidance;
`encoders`: no predictor). The Slurm scripts used for the paper are in `code/slurm/`.

**Train**

| Stage | Command | Time (A100) |
|---|---|---|
| 1. Adapt EO-VAE to EarthNet2021 | `train_eovae.py --config configs/eovae_ft.yaml` | 3.6 h |
| 2. Continued V-JEPA 2 pretraining (predictor initialisation) | `train_stage1.py --config configs/stage1.yaml` | 10.3 h |
| 3. Action-conditioned predictor | `train_stage2_ac.py --config configs/stage2_ac_hybrid_frozen.yaml` | 8 h |
| 4. Decoder alignment | `scripts/cache_forecast_tokens.py --tag hybrid_frozen`, then `train_decoder_align.py --tag hybrid_frozen` | 7.1 h |

Random predictor initialisation (no stage 2), as in the ablation: `model.pred_init=random` on the stage 3 command line.

**Cluster settings.** The job scripts in `code/slurm/` request A100 GPUs from our cluster's partitions (`cscc-gpu-p`,
`cscc-cpu-p`) and QOS. Change the `#SBATCH` lines to your cluster's partition and add `--account` or any other options
it requires.

## Citation

```bibtex
@article{abuhani2026eojepa,
  title   = {{EO-JEPA}: Learning Long-Horizon Dynamics of {Earth} Observation},
  author  = {Abuhani, Diaa Addeen and Abouelhadid, Mohamed Atef and
             Munir, Muhammad Akhtar and Debary, Hiyam and
             Khan, Fahad Shahbaz and Khan, Salman},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

The code in this repository and the EO-JEPA predictor weights are released under the [MIT License](LICENSE). The
fine-tuned EO-VAE weights follow EO-VAE's Apache-2.0 licence; datasets and third-party models keep their own licences
(`THIRD_PARTY.md`).

## Acknowledgements

EO-JEPA builds on [V-JEPA 2](https://github.com/facebookresearch/vjepa2), [DOFA](https://github.com/zhu-xlab/DOFA),
[EO-VAE](https://github.com/nilsleh/eo-vae) and [Tessera](https://github.com/ucam-eo/tessera), and is evaluated on
[EarthNet2021](https://www.earthnet.tech) and the [EO-WM](https://github.com/Luo-Z13/EO-WM) benchmarks with
[ERA5-Land](https://cds.climate.copernicus.eu) weather; we thank their authors for releasing them.
