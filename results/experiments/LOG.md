# Paper revision log

Conventions: new outputs only under `results/experiments/`; every entry records what ran, config hash, checkpoint path,
and numbers. Existing results are never overwritten.

## 2026-10-10 — Phase 0 (audit, no training)

- Cluster state: all `cscc-cpu-p` / `cscc-gpu-p` nodes `down*`; `/l` not mounted on the login node (storage migration,
  Oct 8–21). Read-only audit job `slurm/data_audit.sbatch` (job 310504, `scripts/data_audit.py`) is queued
  (`ReqNodeNotAvail`); it will write `results/experiments/audit/audit.json` (headline numbers re-read from the result JSONs
  with checkpoint step + cfg SHA1, train/test cube and location overlap, Tessera year per split).
- Findings so far: see `results/experiments/PHASE0.md` (sources: job logs under `logs/`, code, papers).
- No training, no evaluation, nothing deleted.

- 2026-10-10: added user-supplied EN21 literature table (SGCL, SGEDCL, Earthformer, HyDiffVeg) to PHASE0.md section 6b; ENS without SSIM derived for every row.
- 2026-10-10: HyDiffVeg treatment decided (report as non-reproducible, unranked); see PHASE0.md.
- 2026-10-10: Earthformer reproduction prepared — `scripts/earthformer_en21.py` (inference without PyTorch Lightning,
  model built from the repo's defaults + `earthformer_earthnet_v1.yaml`, inputs as `EarthNet2021TestDataset`, outputs in
  toolkit format under `/l/.../experiments/preds_earthformer/<split>/earthformer/`), repo cloned at commit 7732b03.
  BLOCKED: the public checkpoint URL (earthformer.s3.amazonaws.com/pretrained_checkpoints/earthformer_earthnet2021.pt)
  returns HTTP 403 (all objects in the bucket, incl. the SEVIR checkpoint); no EN21 mirror found on Hugging Face.
  Nothing run.
- 2026-10-10: Earthformer option 2 (retrain) prepared, nothing run. `scripts/train_earthformer_en21.py` reimplements
  their EN21 recipe without Lightning (v1 yaml at 7732b03: base_units 256, checkpoint_level 0; train channels
  [B,G,R,NIR,mask=ch6], no augmentation; masked MSE; AdamW 5e-4 / wd 1e-5, no decay on LayerNorm + biases; batch 32;
  20 % linear warm-up then cosine to 1e-3·lr; 200 epochs max; val ENS every 5 epochs on a 10 % random split (seed 0,
  list saved), early stop patience 5). Deviations: split seeded (theirs unseeded); TF32 matmuls allowed.
  `scripts/earthformer_en21.py` split into grad-enabled `forward` + no-grad `predict` (same computation).
  `slurm/earthformer_train.sbatch` (MODE=bench | train). Awaiting user OK on GPU-hours; cluster nodes all down*.
- 2026-10-10: user approved Earthformer retraining with a 120 GPU-h cap. Training script now enforces a cumulative
  GPU-hour cap across resumes (`--max_gpu_h`, set to 115 in the sbatch to leave room for inference) and writes `DONE`
  on early stop / max epochs / cap. Submitted job 1 (bench, MODE=bench): Slurm 310534 → `/l/.../experiments/earthformer_bench`.
- 2026-10-12: `results/experiments/tables/main_tables.tex` written by hand (EN21, Extreme, Seasonal, PASTIS, ablations).
  Values from existing results only (step-29000 checkpoint; frozen / aligned decoder); flow head omitted; no bold (no
  CIs vs competitors yet); std placeholders and TODOs for the aligned-decoder per-bin Extreme values (JSON on /l, not
  mounted), the DOFA-latent EO-WM ENS, Earthformer retraining and citations. Regenerate from JSONs when /l is back.
- 2026-10-12: tables: DOFA-latent row filled from logs/ensbench-297090.out (Extreme ENS 0.1830, all-window TN-MAE
  0.1852, DAE 0.2024; Seasonal ENS 0.2947; model ac_meteo_tessera step 30000 + residual read-out step 6000). Aligned-decoder
  per-bin Extreme values exist only in eval/ens_hybrid_aligned/extreme_summer/forecast.json on /l (log printed overall
  values only); still TODO until /l is mounted.
- 2026-10-14: /l back; checkpoints intact (stage2_ac_hybrid_frozen, decoder_align, eovae_ft). Earlier bench 310534
  died at preflight (/l unreadable on gpu-49); 310504 left the queue without output. Filled aligned-decoder per-bin
  Extreme values from eval/ens_hybrid_aligned/extreme_summer/forecast.json (low 0.1112/0.1627, mid 0.1271/0.2626,
  high 0.1235/0.2699; frozen-decoder bins re-read and match the table). Resubmitted audit 311770, Earthformer bench
  311771; job 311772 mirrors all eval/preds/runs JSON + log.jsonl files from /l to results/mirror_l/ on /home.
- 2026-10-14: user confirmed the reported Earthformer EN21 numbers; Earthformer retraining dropped. Bench job 311771
  cancelled (no training ran beyond the speed test start); "our retraining" row removed from the EN21 table, Earthformer
  row kept as reported with a citation TODO. scripts/train_earthformer_en21.py kept, unused.
- 2026-10-14: audit 311770 done (`audit/audit.json`) + overlap check (`audit/overlap.json`, `overlap_full.json`) +
  clean-subset Extreme metrics from saved per-window records (`audit/extreme_clean.json`). 178/1,440 Extreme windows
  overlap a training cube in location and time; effect small (see PHASE0.md section 7). Mirror job 311772: 690 JSON /
  log files (511 MB) copied to results/mirror_l/. Efficiency measurement (inference only): scripts/efficiency.py,
  slurm/efficiency.sbatch, job 311777 → results/experiments/efficiency.json.
- 2026-10-14: efficiency (job 311780, `efficiency.json`): params frozen DOFA 111.3M, EO-VAE enc 40.2M + dec 55.3M,
  predictor 25.0M trained; Earthformer 60.6M. Per cube inference: ours 18.4 TFLOPs (decoder 12.45, EO-VAE enc 2.74,
  predictor 2.72, DOFA ctx 0.47), 538 ms @bs1 / 308 ms @bs8; Earthformer 1.81 TFLOPs, 86 / 80 ms. Ours ~10x the FLOPs.
- 2026-10-14: user reset the paper on weather response (drop Tessera, keep AC, avoid decoding, dataset switch allowed).
  Proposal written: `results/experiments/PLAN_weather_response.md` (GreenEarthNet; split sizes measured on the public S3:
  ≈154 GB total; baseline weights Zenodo 10793870, 2.45 GB, MIT). Nothing launched; awaiting approval of the core
  (≈32 GPU-h) and a storage location.
- 2026-10-14: plan updated: DOFA kept (user question; PASTIS probe reads predicted DOFA block-12 features); EO-VAE-only becomes an ablation.
- 2026-10-14: plan: ERA5-Land is the primary action (global); E-OBS variant only for the equal-input baseline comparison; core now ≈48 GPU-h.
- 2026-10-14: success criteria S1–S5 written into PLAN section 8 before any GreenEarthNet run.
- 2026-10-14: scope corrected by user: temporal tasks broadly (not NDVI only), multiple datasets; PLAN section 9.
- 2026-10-14: read the user's global benchmark methodology (EO multimodal cubes v1: 321 subtiles, 37 locations, monthly
  2019-04..2025-12, S2/S1/Landsat/MODIS/DEM, ERA5 monthly stats via Open-Meteo, IID/climate/spatial/combined splits,
  no temporal split). Implications noted in chat; nothing run.
- 2026-10-14: architecture locked (PLAN section 10). Awaiting go for Phase A (CPU) and GPU budget for Phase B.
- 2026-10-14: loss → fair-CRPS ensemble with noise-conditioned LayerNorm (user). PLAN section 11. B3 cost ≈ ×2 at M=2.
- 2026-10-14: also moved ~/.cache/pip (13 GB, rebuildable cache) to /l/.../backup/pip_cache_from_home_20261014 to get /home under quota; nothing deleted.
- 2026-10-14: /home over quota (writes failing). Moved to /l/users/diaa.abuhani/eojepa/backup/ (nothing deleted):
  results/mirror_l (0.5 GB), ~/.cache/pip (13 GB), ~/geojepa_v2_20260918 (18 GB).
- 2026-10-14: Phase A/B started (user approved A + B1–B5). Jobs: GreenEarthNet download (resubmitted 311864 after the
  /home-quota crash; val_chopped complete, 952 files), ERA5 daily 2016-10..2022-12 (311865; 1-month test 311838 OK:
  0.62 GB / 13.9 min / (31, 18, 153, 281)), baseline env (311866), v2 smoke test 311854 OK (29.3M params; B=8, M=2:
  2.7 s/step at 2 passes, 5.1 s/step at 4 passes, 14–22 GB). B1 EO-VAE check submitted (64 val cubes).
  Code: data/greenearthnet.py, models/predictor_v2.py, models/ndvi_head.py, train_v2.py, configs/v2_gen.yaml,
  scripts/gen/{download_greenearthnet,download_era5_daily,build_gen_weather,encode_gen_latents,eval_v2_gen,smoke_v2}.py.
  Validity mask = official GreenEarthNet eval mask (dlmask < 1 and SCL in {1,2,4,5,6,7}).
- 2026-10-14: B1 done (job 311867, ~0.1 GPU-h): fine-tuned EO-VAE on 64 GreenEarthNet val cubes, clear pixels:
  reflectance MAE 0.0021, NDVI MAE 0.0050 (vegetation 0.0041) → no re-fine-tuning needed (EN21 ceiling 0.0036).
  Saved gen/latents/eovae_check.json. Baseline env resubmitted with pip<24.1 (PL 1.7.7 metadata).
- 2026-10-14 15:10: GreenEarthNet download complete (47,088 .nc incl. targets/weights). B2 latents done (job 311875, ~2 h):
  train 23816 (clear tokens 0.597), val 952 (0.459), ood-t 1904 (0.435), ood-s 10536 (0.315), ood-st 7024 (0.331),
  iid 2856 (0.414). ERA5 job 311874: 16/75 months after 3.8 h (~26–56 min/request, 4 parallel) → ETA ~05:00 10-15.
  Baseline env failed on a Cython sdist build → resubmitted 312294 with Cython + --prefer-binary.
- 2026-10-14: user approved 30 GPU-h for B3 (B1–B5 total ~43 GPU-h). Chain: weather 311877 → smoke 312296 (200 steps,
  400 cubes) → full 312297 → 312298 (resume). total_steps sized from smoke s/step to fit ~28.5 GPU-h (cap 30k).
- 2026-10-14: baseline env OK (/l/.../envs/gen_baselines): torch 1.13.1+cu117, PL 1.7.7, earthnet 0.3.11,
  earthnet-models-pytorch 0.1.0 (contextformer, convlstm_ae, predrnn, simvp, ... ; datasets incl. greenearthnet,
  en21x), `pip check` clean. Pinned late-2022 stack in slurm/gen_baseline_env.sbatch (+pyproj, fire, s3fs, fsspec).
- 2026-10-15 10:30: ERA5 34/75 months after 23 h. CDS queue congested overnight: requests wait 1.5–6 h in "accepted"
  before running (~10 min each once started; checked with scripts/gen/cds_jobs.py). At ~1.1 months/h the remaining
  41 → ~37 h (ETA ~10-16 23:00, inside the 72 h limit). B3 chain still waiting. GreenEarthNet cubes carry daily
  E-OBS (fg, hu, pp, qq, rr, tg, tn, tx) — possible no-download forcing; no soil water.
- 2026-10-15: user chose to wait for ERA5 (no switch to E-OBS). Chain unchanged; ERA5 job 72 h limit ends ~10-17 11:20, ~12 h margin over ETA.
- 2026-10-16 13:35: ERA5 67/75 (missing 2022-04,05,07..12); ~1.2 months/h → ETA ~10-16 20:00–22:00. Transient CDS connection errors auto-recovered.
- 2026-10-17: ERA5 complete (75/75), weather build done — but two bugs surfaced, nothing trained yet:
  (1) smoke 312296 crashed at start: GenLatents read meta["names"], encoder writes meta["name"] (also in eval_v2_gen.py);
  (2) train weather 100 % missing: GreenEarthNet *train* cubes use time units "days since <cube date>" (test splits:
  "days since 1950-01-01"); read_cube assumed 1950 → train starts 1949-12 → no ERA5 match, stats.npz NaN.
  Latent frames unaffected (chosen by s2_avail). Fixed read_cube (parse units), key name; fix job 319927 re-derives
  meta starts (checked vs file-name dates), rebuilds train weather + stats, runs new scripts/gen/check_gen_data.py.
  Chain rebuilt: 319927 → smoke 319928 → full 319929 → 319930 (old 312297/8 cancelled).
- 2026-10-17: fix job 319927 OK: train starts 2017-05-10..2020-01-03 (all match file names; test splits unchanged), train ERA5 missing 0.0000, check_gen_data.py passed on all 6 splits. Smoke 319928 queued.
- 2026-10-17: user asked why ERA5 0.25° not ERA5-Land 0.1°; full B3 319929 put on hold (scontrol hold) pending their choice; smoke 319928 left to run.
- 2026-10-17: user: switch v2 forcing to ERA5-Land; use it for B3 if ready before the smoke test ends, else (if the
  download would take too long) start B3 on ERA5. Existing v1 ERA5-Land (2016-01..2020-06, both sets, area covers all
  GreenEarthNet cubes) reused; downloading 2020-07..2022-12 (jobs 320032 base, 320033 extra; first requests rejected
  by the CDS queue limit, then accepted, ~2 min each). New scripts/gen/build_gen_weather_land.py → gen/weather_era5land:
  v1's 15 ERA5-Land channels + ERA5 tcc, sums ssrd/tp/evap, forcing (N, 15, 167); tested on val with the 54 existing
  months (values sane). Job 320041 (build + check) after both downloads. Forcing source = config data.weather.
  Rule: if the ERA5-Land check passes ≤12 h after the smoke ends → B3 on ERA5-Land; otherwise release 319929 (ERA5).
- 2026-10-17 10:15: smoke 319928 OK (real data, ERA5 forcing): 200 steps in 13.6 min, 4.39 s/step (passes 2→4,
  14→21.6 GB), losses finite; val CRPS 0.965→0.947, spread 0.58→0.69; ensemble-mean val L1 1.47 > persistence 1.27
  (expected at 200 steps / 400 cubes; watch in the full run). → total_steps 23000 (28.5 GPU-h). ERA5-Land downloads
  at 61/84 + 59/84 months (~10/h per set) → ready ~13:00, inside the 12 h rule → B3 on ERA5-Land: 319929/30 cancelled,
  full 320161 → 320162 (OVR data.weather=weather_era5land) after the ERA5-Land build + check 320041.
- 2026-10-17 14:00: ERA5-Land build + check 320041 OK: all 6 splits 0.0000 missing, forcing (N, 15, 167), check_gen_data passed on weather_era5land. B3 320161 queued (Priority).
- 2026-10-17 15:05: B3 320161 running on gpu-08 (ERA5-Land, total 23000, 2.5 s/step at 2 passes). Step 1000 val
  (full val_chopped, M=2): CRPS 0.888 (step-1 deterministic ≈ L1 1.33), spread 0.87, ensemble-mean L1 1.520 vs
  persistence 1.467; no-weather CRPS 0.887 (weather not yet used). Note: a 2-member mean overstates L1 of a wide
  ensemble; plan a val check with M=8 at ~step 5000 (ensemble-mean L1 vs persistence, weather on/off).
- 2026-10-18 11:30: B3 320161 at step 19650/23000 (21.2 h; 4 passes ~5.3 s/step); continues in 320162 (resume).
  Val (full val_chopped, M=2) best CRPS 0.6595 @18k (no-weather 0.6658); ensemble-mean L1 1.109 vs persistence
  1.467 (−24 %). Weather < no-weather on every val since step 3000 (CRPS −0.6 … −1.5 %), small but consistent.
  The planned M=8 check at step 5000 was not run (session ended) — superseded by B5 at M=8.
  Queued: B4 heads 322693 (after 320162) → B5 predict M=8 322694 (resumable; slurm/eval_v2_gen.sbatch).
- 2026-10-18: added a 'cube' series (all clear pixels) to B5 outputs + response suite, for VegSim's cube-mean protocol (arXiv 2606.21961).
- 2026-10-18: B3 part 1 (320161) ended at budget, step 20344, best val CRPS 0.6565 (no-weather 0.6687, L1 1.098 vs
  persist 1.467). Resume job 320162 crashed: torch 2.6 torch.load weights_only=True rejects numpy in last.pt → fixed
  (weights_only=False, own file). Rechained: resume 322810 → B4 322811 → B5 322812 (old 322693/4 cancelled).
  User approved: download baseline weights (job 322807) + J6 after B5.
- 2026-10-18 14:15: B3 resume 322810 and J6 smoke 322832 found held (user_env_retrieval_failed_requeued_held, a node-side login/env failure; /home writable); released with scontrol release.
- 2026-10-18 15:40: gpu-02 fails job launch ("user env retrieval failed", held twice; caught with 1 s polling) →
  excluded in all slurm/*.sbatch and on queued 322810–12. J6 smoke 322832 failed: Contextformer needs timm ≥ 0.9
  (pvt_v2_b0.in1k) → baseline env now smp 0.3.3 + timm 0.9.2 + huggingface_hub 0.20.3 (pins updated). Smoke resubmitted 323125.
  Note: repo test.py discards task.load_from_checkpoint(...) (classmethod) → run_baselines.py loads state_dict strictly.
- 2026-10-18 15:47: J6 smoke 323125 OK — Contextformer 6M seed 42 on ood-t reproduces the paper: R² 0.618, RMSE 0.141,
  NSE 0.094, |bias| 0.092 (published 0.62 / 0.14 / 0.09); 2.2 min inference for 1,904 cubes (→ ~25 min / model for all
  4 tracks, ~4 GPU-h for 10 runs). Scoring moved to CPU (slurm/score_baselines.sbatch, + response suite per baseline).
  Queued per user: J6 323154 after B5 322812 → scoring 323155.
- 2026-10-19 00:15: B3 done (322810): 23000 steps, best val CRPS 0.6565 @20344 (no-weather 0.6687, L1 1.098 vs
  persistence 1.467); final 0.6578. B4 done (322811, 63 min): NDVI heads; training-batch NDVI L1 (one member, all clear
  pixels) ≈ 0.16 at the end, oracle head (true future latents) ≈ 0.031. B5 322812 waiting for a GPU.
- 2026-10-19 01:05: B5 322812 pending (est. start 10:48); submitted 324297 (val + ood-t only, 3 h, 8 CPUs) to backfill early numbers; 322812 skips what it writes.
- 2026-10-19 10:10: first official scores (B5 as run) ood-t R² 0.359 / RMSE 0.175 / NSE −0.43; val 0.329 / 0.186 /
  −0.53; oracle head on true latents ood-t 0.970 / 0.039 / 0.899. BUG found in eval_v2_gen.members(): forecast step
  tokens (cell, frame) were reshaped to (frame, cell) without a permute → every forecast frame given to the NDVI head
  was spatially scrambled (B4 forecast head trained on scrambled tokens too; oracle path true_frames() was correct;
  training unaffected). Fixed (permute 0,1,2,4,3,5). These B4/B5 outputs are invalid. Scoring 322817 cancelled.
  Also fixed to_netcdf.py double <split> path. J6 (baselines) unaffected, left queued.
- 2026-10-19 10:45: fix check 325293 (fixed unpacking, ORACLE head on forecasts, M=4, first 304 ood-t cubes): R² 0.305 /
  RMSE 0.176 / NSE −0.55 vs Contextformer on the same cubes 0.448 / 0.152 / −0.22; worse at every horizon (0–25 d
  RMSE 0.116 vs 0.090) and land cover. Oracle head on forecast tokens = known domain mismatch (v1: aligned decoder −25 %).
  Rerunning B4 with the fix (325311; old heads kept as ndvi_heads_scrambled_20261019.*) → same 304-cube check with the
  forecast head (325312). Full B5 rerun only after that (needs budget OK: ~4–8 GPU-h over).
- 2026-10-19 11:00: user: try Contextformer as decoder of our forecast latents (option 2, est. 15–20 GPU-h). Plan: dump
  forecast latents (train M=2; val/test M=4 + no-weather M=2) → fine-tune released CF6M seed 42 with our latents added
  (zero-init projection) to its future mask tokens, select on val → control: same fine-tune without latents → official
  scores + response suite + weather/no-weather latents. B4 rerun 325311/2 cancelled (superseded). Dump job 325456.
- 2026-10-19 11:30: scripts/gen/cf_decoder.py (CFDecoder = released CF6M + LayerNorm/Linear(128→256) of our forecast
  tokens added to target-frame tokens via the weather-embedding hook, i.e. after CF's mask token; zero-init). CPU test:
  output identical to released CF at init (max |diff| 0.0), grad reaches lat_proj, perturbed proj changes test preds
  (0.25) → injection survives masking. Fine-tunes after dump 325456: with latents 325460, control (no latents) 325461;
  lr 2e-5 (CF) / 5e-4 (new), batch 16, ≤5.5 h each, best on val loss (60 batches).
- 2026-10-19: item 1 (compositional guidance on v1 hybrid) started: eval_hybrid --mode compose saves decoded forecasts of forecast / nocond / no_tessera / no_weather + targets; CPU grid with location cross-fitting next. Smoke 325911. CF-decoder fine-tunes 325460/1 cancelled (GPU submit limit), to resubmit when dump 325456 runs.
- 2026-10-19: backed up to /home/diaa.abuhani/eojepa/results/backup_l_20261019/ (988 MB apparent, 203 MB on disk — /home compresses): v2 B3 best.pt, v1 hybrid frozen best.pt, EO-VAE fine-tune, aligned decoder, all runs/*/log.jsonl, all eval/**/*.json, forcing stats. Not copied: stage1 best.pt (2.4 GB), latents/preds (rebuildable). Shared-Cluster-H100 shutdown notice (26 Oct) is a different cluster (/fsx); no access from here.
- 2026-10-19 14:45: compose smoke 325911 + scripts/compose_search.py OK end-to-end (8 windows; numbers meaningless).
  Full compose eval 326030 (v1 hybrid frozen step 29000, Extreme 1440 + Seasonal 818 windows) writing to /nfs-stor via
  symlink eval/compose_hybrid_frozen (/l at 3.84 TB vs 1.95 TB quota). CF-decoder control resubmitted 326031.
- 2026-10-20 10:50: compose eval 326030 done (reproduces v1 ablation numbers). compose_search 326032 timed out (re-read
  3 forecasts per candidate from NFS: ~600 GB) → restructured to one pass over windows (same smoke numbers, 19 s) →
  327756. CF-decoder fine-tunes OOM at batch 16 → batch 8: 327757 (latents), 327758 (control). J6 scoring 323155 timed
  out after 6/10 models (response suite slow on 35k ood-s pairs) → remaining 5 as parallel CPU jobs 327759–63.
  J6 so far (official, ood-t R² / RMSE / NSE): CF6M s42 0.618/0.141/0.094, s27 0.624/0.142/0.074, s97 0.625/0.141/0.101;
  CF noweather 0.561/0.164/−0.206; ConvLSTM 0.581/0.166/−0.159; ConvLSTM noweather 0.379/0.202/−0.809.
  Response (ood-t, all veg, cube-mean pairs): CF s42 DHR 0.958 PDC 0.811 AC 0.466; CF noweather 0.935 / 0.735 / 0.433.
- 2026-10-20 11:10: user: /l goes offline 2026-10-21 → migrate_l 327922 copies /l/users/diaa.abuhani → /nfs-stor/diaa.abuhani (same layout, priority order, nothing deleted). CF-decoder fine-tunes 327757/8 held until the copy + path switch.
- 2026-10-20 12:10: migration 327922 running (needed CPU slots: cancelled J6 scoring 327760–63 + survey; rerun from
  /nfs-stor after the switch). paths.py added: remaps /l → /nfs-stor inside loaded checkpoints/configs once
  /nfs-stor/diaa.abuhani/eojepa/.MIGRATED_FROM_L exists or /l is gone (world_model, train_stage2.load_stage1,
  predict_en21, eval_eowm, eval_v2_gen patched). CF decoder 327757 was already running (started 10:56; step 7000
  at 70 min) → left to finish on /l; control 327758 released. Final rsync pass needed after they finish.
- 2026-10-20 14:40: compose search 327756 cancelled: 100 CPU-h with no output = thread oversubscription (32 workers × torch default threads). Profiled: 0.02 s per candidate-window single-threaded (~40 CPU-min total). Fixed (torch.set_num_threads(1), OMP/MKL=1), resubmitted. J6 jobs 328108–10 held to give item 1 the CPU slot; /l → /nfs-stor switch done (code sed, marker, verified).
- 2026-10-20 15:00: ITEM 1 RESULT (compose_search 328153; results/experiments/compose/compose_hybrid_frozen.json; tile 2-fold
  cross-fit, paired bootstrap). Extreme: composed vs best single: NDVI MAE 0.1284 vs 0.1335 (CI −.0056…−.0045), trough
  0.1424 vs 0.1488 (CI −.0084…−.0045), DAE 0.1604 vs 0.1532 (CI +.0049…+.0096, worse). Seasonal: NDVI MAE 0.1120 vs
  0.1134 (better), PDC 0.569 vs 0.538 (CI +.008…+.050), DHR 0.732 vs 0.735 and DRR tie. Chosen weights a 0.5–1.0
  (weather), b 0.25–0.75 (Tessera). In-sample grid: NO weighting beats weather-only on all Extreme metrics or Tessera-only
  on all; 2 weightings beat the joint model on all (0.75,0.25 / 0.75,0.5). Seasonal: weather-only ≈ best; 1 combo beats it.
  Verdict: success criterion NOT met — composition fixes the joint model's interference but does not get "best of
  both"; Extreme level-vs-drop is a genuine trade-off front for linear composition.
- 2026-10-21 08:10: CF decoder: with our latents best val loss 0.02203 (step 2000); CONTROL (no latents, same fine-tune)
  0.02202 (step ~2000) → our latents add nothing on val loss; released CF at step 0: 0.02371 (both gains = fine-tuning).
  Latent-run predictions done (all 4 tracks). Official scoring: latents 329586, control predict 329585 → score 329587.
- 2026-10-21: user approved all (driver adapter if headroom says go; EN21 extra tracks; GreenEarthNet-v1 ~35 GPU-h).
  EN21 extreme/seasonal tracks DROPPED: cubes are 60 frames (20+40) and 210 frames (70+140), 2x / 7x our horizon,
  and the EO-WM Extreme/Seasonal benchmarks are 30-frame windows cut from these tracks. Idea 2 (level from Tessera /
  dynamics from weather, scripts/compose_decomp.py) submitted 329601 (CPU).
- 2026-10-21: GreenEarthNet-v1 prep: scripts/gen/build_gen_v1_inputs.py (ERA5-Land 10x10 grids per cube with v1's 15
  channels, EN21 normalisation stats; Tessera v1 prev-year pooled to 16x16 from the cube's lat/lon) → gen_v1/. Val test
  job 329605. J6 scoring 328108–10 held (lowest priority; CPU limit 3).
- 2026-10-21: HEADROOM (compose_headroom 329590): oracle per-window routing (7 weightings) beats best single on ALL
  metrics — Extreme NDVI 0.1301/trough 0.1358/DAE 0.1291 vs 0.1335/0.1488/0.1532; Seasonal NDVI 0.1093/DHR 0.759/
  PDC 0.656 vs 0.1134/0.735/0.538. But the gate on model-forecast features captures none (Extreme ≈ best single,
  CIs incl. 0; Seasonal worse on DHR/DRR). Last try: gate on ERA5-Land forcing features (compose_headroom_forcing 329624).
  CF decoder + latents official ood-t 0.626/0.141/0.094 ≈ released CF seeds (0.618–0.625).
- 2026-10-21: IDEA 2 (compose_decomp 329601) FAILED: level-from-Tessera + dynamics-from-weather improves Extreme trough but drop error +0.03 (CI excl. 0) and Seasonal DHR −0.1 / PDC −0.1; joint-level variant ≈ best single. Dropped.
- 2026-10-21: gv1 inputs val test OK (ERA5-Land grid NaN 6.7 % = sea cells → 0 as v1; Tessera 100 % covered, 0 failed
  tiles); loader check: clear-pixel normalised bands unit-scale (std 0.85–0.98) as EN21. Full build 329630 (train + 3
  test tracks) → fine-tune 329636 (configs/gv1_hybrid.yaml) and zero-shot v1-hybrid eval 329637, both after the build.
- 2026-10-21 20:10: FORCING GATE (329624) FAILED: label accuracy ≈ majority class (Extreme 0.36/0.23 vs 0.34; Seasonal
  0.20/0.13 vs 0.19); gate ≈ best single on Extreme (CIs incl. 0), worse on Seasonal DHR/DRR. Per-window routing: real
  oracle headroom, not predictable from forcing or model features → mixture-of-actions line closed.
  CF decoder official (with latents vs control): ood-t R² 0.626/0.622, NSE 0.094/0.078; ood-s 0.542/0.538; ood-st
  0.588/0.584; val 0.558/0.556 → +0.004 R² consistently, RMSE equal; small.
  gv1 inputs built (train ERA5 NaN 5 %; Tessera >50 % covered: train 0.867, ood-t 1.0, ood-s 0.659 (2017 cubes), ood-st
  0.989). Zero-shot v1-hybrid GreenEarthNet predictions done (329637) → scoring 330981. Fine-tune 329636 waiting for GPU.
- 2026-10-21: user: add UniTS metrics + run 3 seeds. scripts/gen/units_metrics.py (PSNR/SSIM/RMSE/MAE on RGBN + NDVI,
  SAM on RGBN; one stated protocol for every model; baselines re-scored from J6 NetCDF). eval_gv1 --save_rgbn.
  Chain: gv1 fine-tune 329636 → eval 331059 (with RGBN) → official scores + response suite + UniTS metrics 331060.
  3 seeds NOT started: per-seed cost is ~36 GPU-h (23.5 h world model + 7 h aligned decoder + ~5 h evals), i.e. ~70 for
  2 new seeds, not the ~30 quoted; asked the user.
- 2026-10-22: ZERO-SHOT v1 hybrid on GreenEarthNet (no GreenEarthNet training; frozen EO-VAE decoder): R² val 0.556 /
  ood-t 0.611 / ood-s 0.513 / ood-st 0.554 (Contextformer s42: 0.553 / 0.618 / 0.541 / 0.584); RMSE ood-t 0.160 vs
  0.141, NSE −0.10 vs 0.09, |bias| 0.115 vs 0.092 (B08→B8A level shift; fine-tune pending). Variants ood-t R²:
  weather-only 0.587, Tessera-only 0.606, neither 0.585 → joint best.
  User chose seeds option B: world-model seeds 1, 2 (configs/stage2_ac_hybrid_frozen.yaml, run.seed, 24 h jobs),
  evaluated with seed 0's aligned decoder.
- 2026-10-22: UniTS metrics for baselines (CF s42, PredRNN, SimVP, ConvLSTM) + zero-shot gv1: job 333983.
- 2026-10-22: LONG-HORIZON (user priority: more datasets). EN21 official extreme (20→40) and seasonal (70→140) tracks re-opened
  as the AC showcase: eval_long.py chunked rollout (chunk = standard 150-day window; chunk k>0 context = previous chunk's
  last 5 predicted steps; Tessera fixed to the year before the first context frame; persistence from the full context).
  eval/windows.py LONG windows (uid cube|c<k>), SeasonalWindows.build() refactor, score_ens per-frame tables for 40/140.
  Inputs: ERA5-Land full 334092, Tessera 334093 → eval 334118 (afterok) → score: slurm/score_long.sbatch.
  Published (EN21 supplement): extreme persistence 0.1939 / Channel-U-Net 0.2364 / Arcon 0.2215; seasonal 0.2676 / 0.1955 / 0.1587.
  User chose option 2: seed 2 (333979) cancelled; background watcher resubmits it (run.seed=2, run.dir=..._s2) after 334118
  once the GPU submit limit (4) allows.
- 2026-10-22T14:31:01+04:00: seed 1 eval 335208 (after train 333978) → ENS score 335209
- 2026-10-23T01:05:05+04:00: seed 2 eval  (after train 333979) → ENS score 
- 2026-10-23: LONG-HORIZON RESULTS (hybrid frozen step 29000, chunked rollout, official ENS, our persistence):
  extreme forecast 0.2448 / no_weather 0.2467 / persistence 0.1828 (published 0.1939; CU-Net 0.2364, Arcon 0.2215);
  seasonal 0.2021 / 0.2073 / 0.2103 (published persistence 0.2676 — protocol mismatch unresolved; CU-Net 0.1955, Arcon 0.1587).
  Weather helps chunk 0, hurts later chunks (double-counted response on predicted context); persistence strong ~1 yr out.
  User: "do what reports the best results". Added (selection always out-of-fold by MGRS tile, nothing tuned in-sample):
  eval_long --guide w (constant guidance chunks>=1) and --decay gamma (w_k = gamma^k); extreme guide 0/.25/.5/.75
  339673 -> score 339675; seasonal guide 0/.5 + decay .5/.75, 2 shards 339694/5 -> score 339696.
  scripts/blend_long.py: per chunk (variant, a, b): a*V + (1-a)*(b*seasonal_anchor + (1-b)*persistence), seasonal
  anchor = context pixel at the same time of year (t mod 70, +-5 frames), chosen on held-out tiles by refl MAE.
  Smoke 60 seasonal cubes: OOF refl MAE 0.0296 vs forecast 0.0439 / persistence 0.0459. Full (forecast, no_weather
  variants): 339701 extreme, 339702 seasonal (+ official ENS of blend_oof). Rerun with guide/decay variants when ready.
- 2026-10-24: BLEND (forecast/no_weather variants, OOF by tile) official ENS: extreme 0.2606 (75% model + 25% persistence
  in every fold), seasonal 0.2810 (model share 50% chunk 0 → 25–50% later, rest seasonal anchor). Seasonal anchor alone
  (same-time-of-year context pixel) 0.2622 — close to the published "persistence" 0.2676 (possible explanation of our
  persistence mismatch, unverified). Paired cube bootstrap: seasonal blend − anchor +0.0188 [+0.0181, +0.0194],
  − forecast +0.0789; extreme blend − forecast +0.0158 [+0.0152, +0.0164], − persistence +0.0778 (cube-level CIs,
  tile clustering not modelled). Guidance/decay variants still queued (GPU priority); final blend rerun after them.
- 2026-10-24: EXTREME FINAL. Plain model, chunk-2 guidance (chunk 1 full): w=0 0.2496, .25 0.2493, .5 0.2484,
  .75 0.2469, 1 (forecast) 0.2448; no_weather both chunks 0.2467 → weather on real context, off on predicted context
  is the best plain model. Final OOF blend with all variants (340736): 0.2607 (= 0.2606 before; 75% model + 25%
  persistence; chunk-2 variant guide0.75 in 3 of 4 folds — refl-MAE selection, not ENS, so it does not pick w=0).
  Seasonal guidance/decay: shard 0 339694 running, shard 1 339695 waits for seed 2's GPU.
- 2026-10-24: seed 2 paused (requeuehold, dependency afterany seasonal shards 339694/5, resumes from last.pt 13:58).
  Final seasonal blend 340751 after scoring 339696. paper/make_long_figures.py → paper/figures/: tab_long (.tex/.png),
  tab_gains (tile-cluster bootstrap; extreme 4 tiles → within-tile cube resampling), fig_horizon, fig_weather, figures.tex.
  Palette #004179 / #F3C404 + #5E8DC1, #F9E38A, #3B3F45, #9AA0A6. Seasonal tile-cluster CIs: blend − anchor +0.019
  [+0.011, +0.029], − persistence +0.071 [+0.060, +0.082]. Watcher regenerates figures after 340751.
- 2026-10-24: user: "include the other models". Published long-track rows verified from primary PDFs (saved in
  results/): EN21 supp Tab 3 (persistence = CONTEXT MEAN 0.1939/0.2676 — explains our last-pixel mismatch; OLS
  identical), Diaconu 2022 Tab 4 ConvLSTM 0.2140/0.2193, Kladny 2022 Tab S3 SGConvLSTM 0.2740/0.2162,
  SGEDConvLSTM 0.2595/0.1790 (full sub-scores). Earthformer / EO-WM: no long tracks. SGConvLSTM beats our extreme
  blend (0.261). Aligned-decoder long run 340776 (decoder_align, encoder eovae_ft; --guide 1 0) → score 340777 →
  blends 340778/9 (persistence symlinked from frozen run). make_long_figures.py: published + frozen + aligned rows,
  refs gray/unranked; figures use the aligned run once its blends exist. Watchers regenerate figures at the end.
- 2026-10-24: OPERATING MODES agreed (user: keep Tessera, coherent on/off): forecast mode = Tessera on (accuracy
  questions), response mode = Tessera off (weather-response questions), fixed a priori, both reported everywhere;
  Tessera dial b in {0,.25,.5,.75,1}. GEN: forecast R² ood-t 0.611 / response 0.569; PDC ood-s 0.684 / 0.728.
  LAST DAY FOR JOB SUBMISSION — final chain (GPU submit limit 4 → combined jobs; steps independent, failures logged):
  A=341008 comboA (aligned long-horizon guide1/guide0; modes on EO-WM benches; modes on EN21 IID/OOD)
  B=341009 comboB (seasonal guidance/decay shard 1; response-mode long-horizon, aligned decoder)
  S2=341019 seed 2 resume (budget 12 h) + seed eval + PASTIS; 339694 seasonal shard 0 (running)
  CPU: SA=341010 score aligned long → BE=341011 / BS=341012 blends; SG=341013 score seasonal guide/decay → BF=341014
  final frozen blend; SR=341015 score response long; SM=341016 score modes EN21; SS2=341020 score seed 2;
  F=341017 figures (make_long_figures, make_method_figure, make_modes_figures). Pushed to GitHub (b70120e).
- 2026-10-25 evening: user asked to improve the datasets where we trail. (1) GreenEarthNet: signed mean bias per land
  cover is small (±0.02) vs |bias| ~0.10 → per-pixel level error, not a class offset. scripts/gen/anchor_gen.py: per-pixel
  level anchoring pred' = pred + alpha (mean of last K cloud-free context NDVI - first forecast step), (K, alpha) fitted
  on val_chopped only (closed form), applied unchanged to ood-t/s/st; R^2 (squared per-pixel temporal r) is invariant
  by construction; targets RMSE/NSE/bias. Job 343353 (forecast + no_tessera). (2) EN21 IID/OOD: seed 0 + seed 1 mean
  (aligned decoder; scripts/seed_ensemble.py) → preds/seedens_aligned, job 343352. Both CPU-only.
- 2026-10-27: user: need encoder-vs-predictor ablation (no such result exists). Prepared for a second GPU cluster
  (cluster/README.md): (1) eval_hybrid --mode encoders adds latent_persistence (encoders + decoder, no predictor: per
  token the last clear context EO-VAE token held for the horizon; unit-tested); (2) train_stage2_ac model.pred_init=random
  (same config/seed/30000 steps, predictor blocks trunc-normal 0.02 instead of V-JEPA 2 / stage-1 weights; checked).
  Both scored with the frozen decoder (aligned decoder was trained on the V-JEPA model's forecasts). paths.remap honours
  $EOJ_ROOT; cluster/setup.sh rewrites code paths; manifests files_eval (~70 GB) / files_bench_cubes (~41 GB) /
  files_train (~220 GB). GEN level anchoring (343353): ood-t RMSE 0.165→0.153, NSE −0.145→−0.034, R² unchanged;
  seed ensemble (343352): EN21 IID 0.3310 / OOD 0.3223.
- 2026-10-28: final chain complete. comboB: long-horizon response mode (Tessera off) Extreme 0.2810 / Seasonal 0.2582
  (forecast mode 0.2819 / 0.2634; best published 0.274 / 0.219) → long-horizon win does not come from Tessera; response
  + fade 0.2788 / 0.2470. Frozen Seasonal schedules: decay0.75 0.2107, decay0.50 0.2101, guide0.50 0.2114, frozen blend
  0.2813. Seed 2 (30000 steps): EN21 IID 0.3307 / OOD 0.3212; Extreme Summer ENS 0.2727; Seasonal pairs ENS 0.3194.
  3 seeds (aligned): IID 0.3298 ± 0.0008, OOD 0.3207 ± 0.0005, Extreme Summer 0.2715 ± 0.0010, Seasonal pairs
  0.3181 ± 0.0012; PASTIS forecast mIoU 22.85 / 23.76 / 22.66 (100 %), 15.94 / 16.19 / 15.80 (10 %).
  fig_weather (b) now: aligned-decoder input variants (full / weather fade / Tessera off / both).
- 2026-10-30: 3-seed ensemble (349192): EN21 IID 0.3320 / OOD 0.3232 (Earthformer 0.3425 / 0.3252). fig_skill: MAE skill
  vs persistence 0.35–0.48 (year 1), > 0 everywhere; vs same-date-last-year +0.27 → ~0 after ~1 year (Tessera on stays
  ≥ 0, off dips to −0.08); SSIM above persistence, below the real-image seasonal anchor in year 2 → framing: stable
  rollouts that settle onto the seasonal cycle. Tables: EN21 ensemble row, GEN level-calibration rows (official only).
- 2026-10-31: user: "submit an ablation to know where the benefit is from" (on CSCC). Chain (logs/.ablation_ids):
  356766 encoders-only (eval_hybrid --mode encoders: latent_persistence = encoders + frozen decoder, no predictor;
  forecast = V-JEPA-init model; vae_oracle) on EO-WM benches + EN21 → score 356769; 356767 predictor from scratch
  (model.pred_init=random, same config/seed, 30000 steps, budget 23.5 h) → 356768 resume + eval (benches, EN21,
  long tracks; frozen decoder, name scratch_frozen[_long]) → score 356770. Reference for both: V-JEPA-init frozen-decoder
  rows (ens_hybrid_frozen, readout_hybrid_frozen, hybrid_frozen_long forecast).
  Leakage audit 356665 (scripts/leakage_check.py): 84,569 cubes indexed, 0 errors; compare running.

## 2026-10-31 — Train/test leakage audit (pHash + footprints) and clean-subset re-score
- scripts/leakage_check.py (index 84,569 cubes, 0 errors; compare fixed to load index.npz once). Positive control: 3,134/3,134
  same-window EN21 train pairs detected (terrain r > 0.95), median DEM pHash distance 0; unrelated-pair null p1 = 22.
- Same ground + overlapping dates with EN21 train: Extreme 379/4000 (9.5%; official split repeats identical 32UMC/32UNC
  2018 windows in train), IID 31 (0.7%), OOD 37 (0.9%), Seasonal 36 (0.9%, adjacent-MGRS overlap). GreenEarthNet: 0 on all splits.
- scripts/rescore_clean.py: every saved prediction set re-scored without flagged cubes; full-set ENS recomputation matches
  stored *_ens.json. |delta ENS| <= 0.0012 everywhere (largest: persistence); ours: Extreme long 0.2819 -> 0.2821,
  Seasonal long 0.2634 -> 0.2632, blend 0.2921 -> 0.2919, IID 3-seed 0.3320 -> 0.3319, OOD 0.3232 -> 0.3229.
  Results: results/experiments/leakage/{report.json,rescore_clean.json}.

## 2026-11-05: Prior-year anchor (anomaly) model
- Motivation: the long-horizon blend's seasonal anchor carries information the model never sees (the model reads the
  last 10 context frames; EN21 train cubes span 150 days, so no annual cycle is ever observed in training).
- scripts/pair_anchors.py: same tile + pixel window, |gap| >= 300 d, circular day-of-year distance <= 15 d, clear-token
  fraction >= 0.25. Coverage: train 21.6% of cubes (12.8% of frames; 3,135 of 20,321 windows repeat), anchors 97% clear,
  median gap 365 d; IID test 11.0% of cubes (prior years only, before the context end); OOD 0%.
- Model (configs/stage2_ac_hybrid_anchor.yaml): scratch predictor; each step gets the next step's anchor EO-VAE tokens
  (anc_proj, with per-frame availability flags); anchor: residual = the EO-VAE head predicts the departure from the
  anchor; p_drop_anchor 0.15 (ablation flag use_anchor); anchored cubes oversampled to 50% of each epoch.
- CPU smoke test (scripts/smoke_anchor.py) passed. Training: slurm/stage2_anchor.sbatch, submitted by a Slurm CPU job (slurm/submit_anchor_train.sbatch)
  that depends on the queued GPU jobs (any one ending frees a slot under the 4-job submit cap). Evaluation of the long tracks with context-derived anchors: TODO.
- 2026-11-07: long-seed jobs 375312/375313 (scratch s1/s2, V-JEPA s1/s2) and score 375316 cancelled (now run on Jebel).
  long_vjepa_s0 scored (377287): Extreme ENS 0.2448 (MAD .2267 OLS .2867 EMD .2132 SSIM .2665), Seasonal 0.2021
  (MAD .2121 OLS .3786 EMD .1915 SSIM .1387): reproduces the original V-JEPA-init long numbers.
- 2026-11-07: anchor leakage audit (377295, scripts/anchor_audit.py -> results/experiments/leakage/anchor_audit.json).
  Anchors re-derived from the train cube each points to. IID: 11.0% cubes / 6.8% target frames anchored, 100% same
  ground, 0% later than the query frame / window start / last context frame, median gap 365 d (min 350). OOD 0%.
  EO-WM extreme windows 0% (189/1440 share ground with a train cube, but every such train frame is < 300 d before
  the context end: same-season 2018 cubes, excluded by the gap rule). Seasonal-pair windows 0% (their 11 tiles are
  not in EN21 train), so the pair-partner overlap is 0 by construction. => on both EO-WM benchmarks and OOD the
  anchor model runs anchor-free; forecast == no_anchor there. Anchor eval 377296 / score 377297 queued after 375315.
- 2026-11-08: anchor eval 377296 / score 377297 cancelled before starting (user: no anchor evaluation needed). Anchor model not evaluated; final val EO-VAE L1 0.7561 (anchor off 0.7562) vs scratch s0 0.7498. Checkpoint kept at runs/stage2_ac_hybrid_frozen_anchor.
