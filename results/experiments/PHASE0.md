# Phase 0 audit report (2026-10-10)

Status: sources are job logs (`logs/`), code, and papers. File-level re-reads of the result JSONs, the train/test
overlap check and the Tessera year counts are in `scripts/data_audit.py` (job 310504), pending node availability.

## 1. Which checkpoint produced each headline number

| Number | Value | Predictor checkpoint | Pixel decoder | Job / output |
|---|---|---|---|---|
| EN21 IID / OOD ENS | 0.3295 / 0.3203 | `runs/stage2_ac_hybrid_frozen/best.pt` (step 29000) | `runs/decoder_align/best.pt` | 306352 → 306355, `preds/readout_hybrid_aligned` |
| EO-WM Extreme / Seasonal ENS (same model) | 0.2712 / 0.3171 (PDC 0.5867) | same (step 29000) | same | 297090, `eval/ens_hybrid_aligned` |
| EO-WM Extreme / Seasonal as reported in the "headline" summary | 0.2731 / 0.3177 (PDC 0.6005, NDVI 0.1011) | **`runs/stage2_ac_hybrid_flow/best.pt` (step 10000)**, deterministic head | same | 306423, `eval/flow_hybrid_aligned` |
| PASTIS +4.88 / +4.12 mIoU | — | `stage2_ac_hybrid_frozen/best.pt` (step 29000), no decoder | — | 295090, `eval/pastis/stage2_ac_hybrid_frozen_2019-03-01.json` |
| Input ablations (Extreme/Seasonal/ENS) | — | step 29000 | **frozen** EO-VAE decoder (not the final read-out) | 295089 + 296402/296403, `eval/readout_hybrid_frozen` |

**Finding:** one checkpoint (`stage2_ac_hybrid_frozen/best.pt`, step 29000) + `decoder_align/best.pt` does produce
EN21, EO-WM and PASTIS. The EO-WM numbers quoted in the latest summary (0.2731, 0.1011, 0.3177, PDC 0.6005) came from
the *flow* model's deterministic head (a different checkpoint, fine-tuned 10k more steps); they must be replaced by
the step-29000 numbers. The ablations used the frozen decoder and must be rerun with the final read-out (Phase 3).
Logs did not record checkpoint paths or config hashes; from now on LOG.md does.

## 2. Choices made by comparing test-track scores (must move to validation)

| Choice | How it was made | Status |
|---|---|---|
| Weather guidance w (1 vs 0.5) | val (held-out train cubes) picked 0.5 on NDVI MAE; the EN21 / EO-WM headline then used w = 1 after comparing **test** ENS | **test-selected — redo** |
| Read-out: aligned vs frozen EO-VAE decoder | adoption decided after seeing **benchmark** results (val also favours aligned: NDVI 0.0838 → 0.0629) | decision must be justified on val only |
| Decoder-alignment epoch | best of 10 epochs by val score | OK (val, but random-cube val) |
| Latent design (DOFA multi-layer, cloud-weighted vs per-frame vs last layer) | oracle read-outs scored on **EO-WM test windows and EN21 test ENS** | **test-selected — redo on val** |
| Target (EO-VAE vs DOFA latent) | EO-VAE ceilings on **benchmark windows** | **test-selected — redo on val** |
| EO-VAE input set-up (NIR 0.865 µm, +1000 offset, 256 px) | per-band diagnostic on held-out training frames | OK |
| Encoder (DOFA vs V-JEPA 2 vs DOFA+MAE) | **benchmark / EN21 test** scores | **test-selected — redo on val** |
| DOFA frozen vs EMA fine-tuned | training-val drift / collapse diagnostics | OK |
| Conditioning set (E-OBS→ERA5, + Tessera, DEM kept) | Tessera inclusion decided from **benchmark / ENS** results; ERA5 from the global-scope design goal | Tessera: **test-selected — redo on val** |
| Location token removed | a-priori (redundancy argument), before results | OK |
| Predictor checkpoint (`best.pt`) | best val EO-VAE L1 on the random 2 % val split | OK in principle; val is not tile-held-out |
| Rollout curriculum, p_drop, lr, steps, widths | fixed a priori, never tuned | OK |
| Flow-head sample count k | test curves | moot (flow head removed from the paper) |
| PASTIS probe lr / steps | fold 4 (validation fold) | OK |

Validation split today: `data/cubes.is_val` = md5(cube name) < 2 % → **random by cube, not by tile/region** (Phase 1 fixes).

## 3. Tessera v1 data periods

- TESSERA v1 was pretrained self-supervised on S1 + S2 time series from **3,012 globally distributed MGRS tiles, years
  2017–2024** (Feng et al., arXiv 2506.20380), which includes Europe; each released annual embedding uses only that
  calendar year's observations.
- We feed the embedding of **(window start year − 1)**: EN21 cubes starting 2018 get 2017, etc.; cubes starting 2017
  get no embedding (null token; no 2016 release); EO-WM Extreme (2018 summer) gets 2017; PASTIS (2019 window) gets 2018.
  Exact per-split year counts and coverage: pending audit job.
- **Flag:** the embedding we feed never contains test-year observations, but the TESSERA *encoder weights* were trained
  on unlabeled imagery from 2017–2024 that very likely includes the EN21 / EO-WM test periods and possibly regions
  (transductive, label-free exposure). Same caveat applies to DOFA and EO-VAE (TerraMesh) pretraining corpora. We cannot
  check tile-level overlap without the TESSERA tile list; recommend stating it as a limitation and/or an ablation
  without Tessera (Phase 3 has it).

## 4. Decoder-alignment and training-data hygiene (code-level)

- Predictor: EN21 `train` split only (`train_utils.make_loaders` → `train_val_split`).
- EO-VAE fine-tune: `train_val_split` train part (val part for model selection).
- Decoder alignment: forecast tokens cached for `train_val_split` train (23,411 cubes) and val (493 cubes)
  (`scripts/cache_forecast_tokens.py`); `train_decoder_align.py` asserts the cached names equal those lists.
- EO-WM windows come from EN21 `seasonal_test_split` / extreme test cubes; PASTIS is read only by evaluation scripts
  (`eval_pastis.py`, `build_pastis.py`, `extract_tessera_pastis.py`). No EO-WM or PASTIS data enters any training loss.
- Normalisation stats (bands, DEM, ERA5) computed on EN21 train cubes.
- Pending (audit job): same-cube / same-location / shared-tile overlap between EN21 train and the IID, OOD, Extreme and
  Seasonal test cubes. EN21's IID track shares tiles with train by design; whether the EO-WM windows do is to be reported.

## 5. PDC 0.600 vs 0.59

- 0.6005 = `eval/flow_hybrid_aligned/seasonal_pairs/forecast.json` (flow checkpoint, step 10000, deterministic head,
  aligned decoder).
- 0.5867 (reported as 0.59) = `eval/ens_hybrid_aligned/seasonal_pairs/forecast.json` (step-29000 checkpoint, aligned
  decoder). The single-checkpoint number is 0.5867.

## 6. Published EarthNet2021 IID / OOD ENS

| Model | IID ENS | OOD ENS | Venue | Protocol | Verified |
|---|---|---|---|---|---|
| Persistence (context mean) | 0.2625 | 0.2587 | Requena-Mesa et al., 2021 | official EN21 toolkit, 10 → 20 frames | via Diaconu et al. table |
| Arcon | 0.2803 | 0.2655 | Requena-Mesa et al., 2021 | same | yes (Diaconu et al. Tab.) |
| Channel-U-Net | 0.2902 | 0.2854 | Requena-Mesa et al., 2021 | same | yes (Diaconu et al. Tab.) |
| ConvLSTM | 0.3266 | 0.3204 | Diaconu et al., EarthVision 2022 | same, components MAD/OLS/EMD/SSIM given | **yes (PDF)** |
| Earthformer | ? | ? | Gao et al., NeurIPS 2022 | repo links EN21 IID/OOD leaderboard entries and a public EN21 checkpoint | **no — numbers not found in the retrieved paper versions** |
| HyDiffVeg | ? | ? | Springer chapter, 2025 (claims +10.8 % / +15.2 % over prior SOTA on EN21) | unknown | **no — paywalled** |
| Contextformer | n/a | n/a | Benson et al., 2024 | GreenEarthNet / EN21x, RMSE / NSE / R², not ENS | not comparable |
| EO-WM | n/a | n/a | arXiv 2606.27277 | own Extreme / Seasonal benchmarks | not an EN21-track result |

**Implication:** ConvLSTM is not necessarily the strongest published EN21 result; Earthformer and HyDiffVeg may be
stronger and must be verified before any comparison wording. Earthformer's public EN21 checkpoint would also allow
per-cube predictions for a paired bootstrap (Phase 2 option).


## 6b. Published EN21 numbers supplied by the user (2026-10-10; table as pasted, source to be cited)

Components (IID / OOD, MAD, OLS, EMD, SSIM) as pasted; ENS re-derived as the harmonic mean of the four component means
(matches the pasted ENS within 0.0003 for every row except ConvLSTM-as-pasted: 0.3247 vs pasted 0.3266, because of its MAD;
Diaconu et al.'s MAD 0.2638 reproduces 0.3266 exactly, so the pasted MAD is likely a transcription error), and ENS
without SSIM as the harmonic mean of MAD, OLS, EMD.

| Model | IID ENS | IID ENS w/o SSIM | OOD ENS | OOD ENS w/o SSIM |
|---|---|---|---|---|
| Persistence (EN21 paper) | 0.2626 | 0.2465 | 0.2587 | 0.2449 |
| Channel-U-Net | 0.2902 | 0.2663 | 0.2853 | 0.2648 |
| Arcon | 0.2803 | 0.2568 | 0.2655 | 0.2468 |
| ConvLSTM (this table) | 0.3247 | 0.2851 | 0.3201 | 0.2845 |
| ConvLSTM (Diaconu et al. PDF) | 0.3266 | 0.2871 | 0.3204 | 0.2848 |
| SGCL | 0.3173 | 0.2799 | 0.3146 | 0.2803 |
| SGEDCL | 0.3163 | 0.2794 | 0.3121 | 0.2786 |
| Earthformer | 0.3425 | 0.2969 | 0.3255 | 0.2888 |
| HyDiffVeg | 0.3796 | 0.3302 | 0.3747 | 0.3241 |
| Ours (hybrid, aligned decoder, step 29000) | 0.3295 | 0.2899 | 0.3203 | 0.2854 |

Notes:
- ConvLSTM MAD differs from Diaconu et al. (2022) Table: 0.2589 vs 0.2638 (IID), 0.2533 vs 0.2541 (OOD); ENS,
  OLS, EMD, SSIM agree. Keep the primary source's value and note the discrepancy.
- HyDiffVeg is far ahead on OLS / EMD / SSIM but not on MAD. It is a diffusion (probabilistic) model; the EarthNet2021
  toolkit scores several predictions per cube and keeps the best per cube, so whether HyDiffVeg submitted multiple
  samples (best-of-N) and which toolkit version it used must be checked before comparing a single deterministic forecast
  against it.
- Earthformer (0.3425 / 0.3252) is above our current single-seed numbers on both tracks; a public EN21 checkpoint exists
  (paired-bootstrap option in Phase 2).

### Decision note on HyDiffVeg (2026-10-10)
The user considers HyDiffVeg's numbers untrustworthy (journal chapter, no code). Plan: cite it and list its reported
numbers in the EN21 table, marked as reported, not reproducible and with an unknown sampling protocol (possibly
best-of-N), excluded from ranking / bold. Primary comparisons: reproducible baselines (Earthformer via its public EN21
checkpoint, ConvLSTM as published).

## 7. Audit job results (2026-10-14, job 311770 + `scripts/audit_overlap.py`, `scripts/audit_extreme_clean.py`)

Provenance (cfg SHA1 of the saved config): predictor `stage2_ac_hybrid_frozen/best.pt` step 29000, cfg `abd0eb1d088c`;
decoder `decoder_align/best.pt` step 52668 (epoch 9), cfg `bf21a9e8fbc5`; EO-VAE `eovae_ft/best.pt` step 19000, cfg
`fdc0f621ec41`; flow model (not reported) step 10000, cfg `5d5df59fc368`. Full output: `audit/audit.json`.

Train / test overlap (train = EN21 `train`, 23,904 cubes incl. the 2 % val):
| Eval set | n | same cube | same location | same location AND overlapping dates | shared tiles |
|---|---|---|---|---|---|
| EN21 IID | 4,219 | 0 | 1,213 | not checked (IID shares regions with train by design of EN21) | 82 |
| EN21 OOD | 4,214 | 0 | 0 | 0 | 0 |
| EO-WM Extreme (2018) | 1,440 windows | 0 | 189 | **178** | 4 |
| EO-WM Seasonal (2017 cubes) | 818 windows | 0 | 0 | 0 | 0 |

**Finding:** 178 / 1,440 Extreme Summer windows (12 %) cover the same 128 x 128 px location as an EN21 training cube
whose dates overlap the window (e.g. train cube 32UNC 2018-06-20 to 2018-11-16 vs window 32UNC 2018-01-31 to
2018-11-26, same pixel box): the predictor saw part of these targets in training. Effect on our numbers is small
(`audit/extreme_clean.json`, per-window means, so not identical to the pixel-weighted overall values):
aligned decoder all 1,440 vs clean 1,262 windows: NDVI MAE 0.1035 vs 0.1044, pixel MAE 0.0292 vs 0.0295, DAE 0.2317
vs 0.2301; frozen decoder: NDVI 0.1362 vs 0.1374, DAE 0.1565 vs 0.1552. The overlapping windows score better on MAE
and worse on DAE. Whether the EO-WM baselines were trained on EN21 train (same overlap) is unknown. Decision needed:
report the clean subset alongside (recommended), or the full set with a footnote.

Tessera: year y-1 = 2016 has no v1 release, coverage 0 % → null token for 13 % of train cubes, 14 % IID, 10 % OOD,
29 % of Seasonal windows; other years ≥ 99.7 % covered. Extreme windows all use 2017 (100 %). PASTIS uses 2018 (100 %).
