"""J6: inference of the released GreenEarthNet baselines (Zenodo 10793870, MIT) on the test tracks, written as the
official NetCDF predictions (earthnet-models-pytorch v0.1.0 SpatioTemporalTask.test_step). Runs in the baseline env.

Differences from the repo's test.py, on purpose:
- the checkpoint is loaded explicitly (state_dict, strict): test.py calls task.load_from_checkpoint(...) and discards
  the returned object (a classmethod), so its weights would not reach the tested model;
- single GPU, no DDP; DataLoader workers capped by --workers;
- a (model, track) is skipped when its prediction count already equals the track's cube count (resumable).
Output: <out>/<model>/<track>/<season>/<cube>.nc; one JSON line per run in <out>/runs.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from argparse import ArgumentParser
from pathlib import Path

import pytorch_lightning as pl
import torch

REPO = Path("/home/diaa.abuhani/eojepa_third_party/greenearthnet")
WEIGHTS = Path("/nfs-stor/diaa.abuhani/eojepa/weights/greenearthnet/model_weights")
GEN = Path("/nfs-stor/diaa.abuhani/eojepa/data/greenearthnet")
# priority order: if the job runs out of time, the most important comparisons are done first
MODELS = ["contextformer/contextformer6M/seed=42", "contextformer/noweather/seed=42",
          "predrnn/predrnn1M/seed=42", "simvp/simvp6M/seed=42", "convlstm/convlstm1M/seed=42",
          "predrnn/noweather/seed=42", "simvp/noweather/seed=42", "convlstm/noweather/seed=42",
          "contextformer/contextformer6M/seed=97", "contextformer/contextformer6M/seed=27"]
TRACKS = ["val_chopped", "ood-t_chopped", "ood-s_chopped", "ood-st_chopped"]


def run(model: str, track: str, out: Path, workers: int, batch: int):
    from earthnet_models_pytorch.data import DATASETS
    from earthnet_models_pytorch.model import MODELS as ARCH
    from earthnet_models_pytorch.task import SpatioTemporalTask
    from earthnet_models_pytorch.utils import parse_setting

    s = parse_setting(str(REPO / "model_configs" / f"{model}.yaml"), track=track)
    s["Data"].update(base_dir=str(GEN) + "/", test_track=track, num_workers=workers, test_batch_size=batch)
    pred_dir = out / model.replace("/", "_") / track
    s["Task"]["pred_dir"] = str(pred_dir)
    args = lambda d: [f"--{k}={v}" for k, v in d.items()]
    dp = DATASETS[s["Setting"]].add_data_specific_args(ArgumentParser())
    dm = DATASETS[s["Setting"]](dp.parse_args(args(s["Data"])))
    mp = ARCH[s["Architecture"]].add_model_specific_args(ArgumentParser())
    net = ARCH[s["Architecture"]](mp.parse_args(args(s["Model"])))
    tp = SpatioTemporalTask.add_task_specific_args(ArgumentParser())
    task = SpatioTemporalTask(model=net, hparams=tp.parse_args(args(s["Task"])))
    ck = torch.load(WEIGHTS / f"{model}.ckpt", map_location="cpu")
    task.load_state_dict(ck["state_dict"], strict=True)
    trainer = pl.Trainer(accelerator="gpu", devices=1, logger=False, enable_progress_bar=False,
                         enable_checkpointing=False)
    dm.setup("test")
    t0 = time.time()
    trainer.test(model=task, datamodule=dm, ckpt_path=None)
    return pred_dir, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/nfs-stor/diaa.abuhani/eojepa/preds/baselines")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--tracks", nargs="+", default=TRACKS)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    for k in [k for k in os.environ if k.startswith("SLURM")]:
        del os.environ[k]                                             # as test.py: keep Lightning off SLURM mode
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(REPO))
    for model in a.models:
        for track in a.tracks:
            n_targ = len(list((GEN / track).rglob("*.nc")))
            pdir = out / model.replace("/", "_") / track
            n_pred = len(list(pdir.rglob("*.nc"))) if pdir.exists() else 0
            if n_pred == n_targ:
                print(f"{model} {track}: done ({n_pred})", flush=True)
                continue
            _, sec = run(model, track, out, a.workers, a.batch)
            n_pred = len(list(pdir.rglob("*.nc")))
            rec = {"model": model, "track": track, "cubes": n_pred, "targets": n_targ, "minutes": round(sec / 60, 1)}
            print(json.dumps(rec), flush=True)
            with open(out / "runs.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
