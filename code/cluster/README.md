# Encoder-vs-predictor ablation on another GPU cluster

Question: does the benefit come from the V-JEPA 2 predictor or from the encoders (DOFA + EO-VAE) alone?

| Run | What it isolates | GPU time |
|---|---|---|
| `eval` → `latent_persistence` | encoders + decoder, **no predictor**: per token the last clear context EO-VAE token, held for the horizon and decoded | ~1–2 h |
| `train` + `eval_scratch` | same architecture, inputs, seed and 30 000-step schedule, predictor **randomly initialised** (no V-JEPA 2 / stage-1 weights) | ~24 h + ~2 h |

Both are scored with the **frozen** EO-VAE decoder (the aligned decoder was trained on the V-JEPA-initialised model's
forecasts and would favour it). Reference numbers for the V-JEPA-initialised model with the frozen decoder are on
CSCC (`eval/ens_hybrid_frozen`, `preds/readout_hybrid_frozen`); `eval` also re-runs it (`forecast`) as a check that
the new cluster reproduces them.

## 1. Copy data (from a machine that can reach CSCC)

`$SRC` = `cscc:/nfs-stor/diaa.abuhani/eojepa`, `$EOJ_ROOT` = data directory on the new cluster.

```bash
rsync -a --info=progress2 --files-from=cluster/files_eval.txt        $SRC/ $EOJ_ROOT/   # ~70 GB: start first
rsync -a --info=progress2 --files-from=cluster/files_bench_cubes.txt $SRC/ $EOJ_ROOT/   # ~41 GB: benchmark cubes
rsync -a cscc:/home/diaa.abuhani/geojepa/_diag/en/earthnet-0.3.11/ $EOJ_ROOT/third_party/earthnet-0.3.11/
rsync -a --info=progress2 --files-from=cluster/files_train.txt       $SRC/ $EOJ_ROOT/   # ~220 GB: training only
rsync -a --info=progress2 --files-from=cluster/files_long.txt        $SRC/ $EOJ_ROOT/   # ~270 GB: optional, long tracks
rsync -a cscc:/home/diaa.abuhani/eojepa/code/benchmark_csv/ <repo>/code/benchmark_csv/            # git-ignored benchmark lists
```

## 2. Set up (once)

```bash
git clone <repo> eojepa && cd eojepa
EOJ_ROOT=/path/to/data bash cluster/setup.sh    # rewrites CSCC paths, builds .env (Python 3.11), checks inputs
```

## 3. Run (inside `tmux`, so the jobs survive the session)

The session needs ≥16 CPUs and ≥128 GB RAM (10 data-loader workers per job).

```bash
export EOJ_ROOT=/path/to/data
bash cluster/run_ablation.sh eval     # GPU 1 (GPU=1 default)
bash cluster/run_ablation.sh train    # GPU 0; stops at 30000 steps or after BUDGET_H=11 h — rerun to resume
bash cluster/run_ablation.sh eval_scratch   # after training finished (logs/train_scratch.log shows step 30000)
bash cluster/run_ablation.sh eval_long      # optional, after eval_scratch: EN21 long-horizon tracks
bash cluster/run_ablation.sh score    # CPU: official ENS for the EN21 (and long-track) predictions
```

Results: `$EOJ_ROOT/eval/{encoders_frozen,scratch_frozen}/{extreme_summer,seasonal_pairs}/*.json`,
`$EOJ_ROOT/preds/{encoders_frozen,scratch_frozen}/{iid,ood}_test_split/*_ens.json`. Copy those (small) back to CSCC.
