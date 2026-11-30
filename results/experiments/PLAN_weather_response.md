# Reset plan: action-conditioned latent world model for vegetation response to weather (2026-10-14)

Status: proposal, nothing launched. Supersedes the EN21-ENS framing. Decisions by the user: centre the paper on weather
response; drop Tessera; keep action conditioning (AC); avoid pixel decoding (decoded outputs only for comparison
figures); switching dataset allowed.

## 1. Claim

An action-conditioned world model that rolls out Sentinel-2 states in a frozen latent space, driven by daily weather,
predicts *how vegetation responds to weather*: the direction and size of NDVI departures between wet and dry years, and
during the 2022 European drought. It reads NDVI out of the latent with a light probe, never decoding images.
Efficiency is a secondary claim, and it is made only if measured (section 5).

## 2. Dataset: GreenEarthNet (Benson et al., 2024)

- Same Sentinel-2 cubes as EN21 (128 × 128 px, 20 m), re-processed: learned cloud mask (`s2_dlmask`), B02/B03/B04/**B8A**
  (B8A matches the wavelength EO-VAE was pretrained with, which removes our EN21 B08→B8A workaround), daily cube-averaged
  E-OBS (8 vars: rr, tg, tn, tx, pp, hu, fg, qq), DEMs (ALOS, Copernicus, NASA), ESA WorldCover.
- Task: 10 context frames (50 days) → 20 target frames (100 days), 5-daily; target NDVI.
- Splits (public S3, sizes measured today): train 23,816 cubes 2017–2020 (80.4 GB); val_chopped 952 files (3.2 GB, 2020);
  ood-t_chopped 1,904 (6.3 GB, 2021–2022, val locations); ood-s_chopped 10,536 (32.3 GB, 2017–2019, new regions);
  ood-st_chopped 7,024 (23.4 GB, 2021–2022, ood-s locations); iid_chopped 2,856 (8.7 GB). Total ≈ 154 GB. Licence
  CC-BY-NC-SA.
- Official metrics on vegetation pixels (cropland, forest, grassland, shrubland; min NDVI > 0, NDVI std > 0.1): R², RMSE,
  NSE, |bias|, and outperformance vs climatology. Published (ood-t): Contextformer R² 0.62 / RMSE 0.14 / NSE 0.09,
  PredRNN 0.62 / 0.15 / 0.03, SimVP 0.60 / 0.15 / 0.03, ConvLSTM 0.58 / 0.16 / −0.13, Earthformer 0.52 / 0.16 / −0.13,
  climatology 0.58 / 0.18 / −0.34.
- **Pretrained weights for these baselines are public** (Zenodo 10793870, `model_weights.zip`, 2.45 GB, MIT). This makes
  per-cube paired tests possible, and lets us run the same weather-response tests (incl. weather swaps) on every baseline.
- Natural experiments are built in: ood-t revisits the val locations in 2021 and 2022 (2022 = drought), and ood-st
  revisits the ood-s locations in 2021–2022. Each location therefore has several years with different weather.

## 3. Model (v2)

| Part | v1 (EN21) | v2 (proposed) |
|---|---|---|
| State encoder | frozen DOFA (input + latent target) + frozen EO-VAE tokens | **keep both** (2026-10-14, user): DOFA = semantic/spatial context and the representation-space target (the PASTIS probe reads its predicted block-12 features); EO-VAE = precise state for NDVI. EO-VAE-only kept as one ablation |
| Encoder resolution | 128 → 256 px upsampled (4× cost) | test native 128 px (16 × 16 latent, no upsampling); keep 256 px only if the reconstruction ceiling demands it |
| Action | ERA5-Land 15-ch, 10 × 10 grid at ~10 km, 90 antecedent days | **ERA5-Land primary** (user, 2026-10-14: global coverage): same 15 channels, all near-surface / single-level (no pressure levels); extend the download to 2020-07 … 2022-12 and to the GreenEarthNet test regions. E-OBS (8 vars, cube-averaged, Europe only) = one equal-input variant for the comparison with the released baselines, which were trained on E-OBS |
| Static | DEM, date, Tessera prefix | DEM, ESA WorldCover, date; **no Tessera** |
| Predictor | block-causal 12 × 384 | same; add KV caching in rollout (exact, about 5× cheaper) |
| Read-out | EO-VAE decoder (aligned) → pixels | **NDVI probe** on latents (trained on true latents, frozen); EO-VAE decoder only for qualitative figures |

Weather-response levers, tested only after the baseline v2 numbers exist and selected on val_chopped: classifier-free
weather guidance (weather dropout already in training); anomaly-weighted latent loss (up-weight frames whose NDVI departs
from the context-based expectation); ERA5-Land soil-water / antecedent-weather action.

## 4. Evaluation

1. GreenEarthNet official metrics on ood-t, ood-s, ood-st, using the official scorer (`earthnet` score_v2), for us and all
   released baselines, with per-cube paired bootstrap.
2. **Weather-response suite** (new; the paper's core), from NDVI read-outs:
   - matched pairs, same location and season in different years: DHR (direction), PDC (Spearman of predicted vs observed
     ΔNDVI), DRR (magnitude ratio), as defined in EO-WM;
   - 2022 drought subset: anomaly correlation and RMSE of NDVI departures from climatology;
   - interventions: same context with the weather swapped between years, giving response curves of ΔNDVI vs
     precipitation/temperature anomaly per land cover. Run identically on Contextformer et al.
3. Secondary, cross-dataset: the EO-WM Seasonal and Extreme Summer benchmarks (EN21 windows, E-OBS from the EN21 cubes),
   reported on the clean Extreme subset (178 windows overlap training cubes, PHASE0 section 7).

## 5. Efficiency, measured not claimed

Per cube, no decoding: EO-VAE encoder on 10 context frames + predictor rollout with KV cache + NDVI probe. Measured with
`scripts/efficiency.py`, against Contextformer (6M / 16M) and Earthformer. Expected ≈ 1.2 TFLOPs per cube at native
128 px vs Earthformer 1.81; this must be measured. Contextformer is small and may be cheaper than ours; we report
whatever comes out.

## 6. Job list (estimates; nothing launched)

| # | Job | Resource | Estimate |
|---|---|---|---|
| J0 | Download GreenEarthNet (154 GB) + baseline weights (2.5 GB) | CPU / network | hours |
| J1 | Convert cubes to our format (bands, dlmask, E-OBS, DEM, WorldCover) | CPU | hours |
| J2 | EO-VAE reconstruction ceiling on GreenEarthNet at 128 px and 256 px; fine-tune at 128 px if needed | GPU | 1 + 4 GPU-h |
| J3 | Encode latents, all splits | GPU | ~3 GPU-h |
| J4 | NDVI probe on true latents | GPU | ~1 GPU-h |
| J0b | ERA5-Land download 2020-07 … 2022-12 (+ wider box if the ood-s regions need it), 2 variable sets | CPU / CDS queue | ~1 day |
| J5 | Predictor v2 (ERA5-Land action), seed 0 | GPU | ~16 GPU-h |
| J5b | Predictor v2 with the E-OBS action (equal inputs to the baselines) | GPU | ~16 GPU-h |
| J6 | Baseline inference (Contextformer 6M/16M, ConvLSTM, PredRNN, SimVP, Earthformer) incl. weather swaps | GPU | ~4 GPU-h |
| J7 | Scoring + weather-response suite + efficiency | GPU + CPU | ~3 GPU-h |
| | **Core subtotal** | | **≈ 48 GPU-h** |
| J8 | Weather-response improvements (1–2 variants, chosen on val) | GPU | 16–32 GPU-h |
| J9 | Seeds 1–2 of the final model | GPU | ~32 GPU-h |
| | **Total** | | **≈ 96–112 GPU-h** |

## 7. Open decisions

1. Approve the core (≈ 48 GPU-h) before J8/J9.
2. Storage: ≈ 154 GB raw + ≈ 50 GB latents. `/l` is being migrated by 2026-10-21; `/nfs-stor/diaa.abuhani` does not exist yet.
3. DOFA: kept (user, 2026-10-14); EO-VAE-only as an ablation.
4. EN21/EO-WM results: keep as the secondary cross-dataset evaluation (recommended), or drop.

## 8. Lock-in: success criteria fixed before any run (2026-10-14)

The paper is competitive only if all of these hold on the test splits (selection on val_chopped only; 3 seeds;
per-cube paired bootstrap vs the released baselines):
- **S1 skill:** official GreenEarthNet R² / RMSE / NSE on ood-t, ood-s, ood-st at least level with Contextformer; the CI
  does not show us worse.
- **S2 response (headline):** matched-pair DHR and PDC above every released baseline with CIs excluding them, on pairs
  restricted to non-rotating vegetation (forest, grassland, shrubland). Cropland pairs are reported separately, because
  crop rotation confounds same-field year pairs.
- **S3 drought:** better anomaly correlation in the 2022 subset than Contextformer and climatology.
- **S4 global:** the same ordering on the user's global benchmark.
- **S5 mechanism:** ablations show each part matters: no weather, EO-VAE-only (no DOFA), DOFA-only, and guidance w.

Required for credibility whatever the numbers: a forecast-weather scenario (future weather replaced by climatology, or
by a real forecast), and a limitations section on frozen-encoder pretraining exposure. Terminology: weather is an
exogenous forcing, not a controllable action, so the paper states the analogy explicitly or uses "forcing-conditioned".

## 9. Scope correction (2026-10-14, user)

The focus is temporal tasks in general, not NDVI, across several datasets. GreenEarthNet (NDVI) becomes one task
among several. The read-out becomes task-specific light heads on the predicted latents (NDVI probe only for
GreenEarthNet). The criteria in section 8 are to be re-stated per task once the task suite is chosen. Pending from the
user: the contents of their global benchmark (bands, cadence, labels/tasks), the deadline, and which downstream
datasets to include.

## 10. Architecture locked from evidence (2026-10-14; supersedes sections 3 and 9 where they differ)

Action-forcing world model for temporal tasks. Kept = shown to work; dropped = shown not to help, or not needed.
- State: frozen fine-tuned EO-VAE tokens for optical imagery (16 x 16 grid). Low-dimensional fields (MODIS NDVI/EVI,
  Landsat LST, S1 VV/VH) enter as trained linear patch tokenizers on the same grid, with a modality embedding.
  Kept: EO-VAE (near-lossless, best on every physical metric). Dropped: DOFA semantic head → ablation only (no semantic
  labels in the temporal tasks); EMA encoder fine-tuning (collapsed); Tessera; location token; DEM (negligible);
  DOFA-MAE; V-JEPA 2 video encoder.
- Forcing (action): per-step ERA5 statistics (18 daily fields x mean/min/max/std + sums, as in the global benchmark) plus
  step duration and an antecedent-period summary → MLP → one token per step. Same definition for 10-day
  (GreenEarthNet) and monthly (global) steps; ERA5 0.25 deg everywhere.
- Time: date token (day of year, year, Δt); missing steps are fully masked steps.
- Predictor: block-causal 12 x 384 initialised from V-JEPA 2; teacher forcing + rollout curriculum; action dropout
  p = 0.15 (enables no-weather ablation and guidance); KV cache at inference.
- Loss: L1 on clear EO-VAE tokens + L1 on low-dim field tokens. Dropped: flow-matching head.
- Read-out: task heads trained on *forecast* latents of training cubes (the lesson of decoder alignment); EO-VAE
  decoder for figures only.
- Data order: GreenEarthNet (pretraining + benchmark with released baselines) → global benchmark (fine-tune; temporal
  split) → EO-WM / EN21 (secondary weather-response evaluation).

## 11. Loss changed to a CRPS-trained ensemble (user, 2026-10-14; replaces the L1 loss of section 10)

- Noise: per member and per rollout step, a 32-d Gaussian vector → MLP → scale/shift of every LayerNorm in the 12
  predictor blocks and the final norm (conditional LayerNorm, zero-initialised so the V-JEPA 2 initialisation is
  unchanged at step 0), as in AIFS-CRPS / FGN.
- Training: M = 2 members per sample (M = 4 if budget allows); each member rolls out its own trajectory in the rollout
  passes. Fair CRPS per scalar token dimension on clear tokens:
  mean_m |x_m − y| − 1/(2M(M−1)) Σ_{m≠m'} |x_m − x_m'|, averaged over clear tokens, steps and dims (EO-VAE tokens and
  low-dim field tokens).
- Inference: M members, each with its own KV cache, so no iterative sampling. Guidance per member (conditional and
  unconditional passes share the member's noise).
- Evaluation: ensemble mean for MAE-type metrics; individual members or low quantiles for trough / drought / DAE;
  CRPS, spread–skill and rank histograms as calibration evidence. Task heads are trained on member latents, not the mean.
- Cost: training compute scales about ×M for the predictor. B3 goes from ~16 to ~30 GPU-h at M = 2.
