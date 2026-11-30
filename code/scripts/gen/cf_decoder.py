"""Contextformer as the decoder of our forecast latents (user, 2026-10-19). Runs in the baseline env.

Model: the released Contextformer 6M (earthnet-models-pytorch v0.1.0, MIT; seed 42 weights, Zenodo 10793870) with one
addition: the v2 world model's forecast EO-VAE tokens of each target frame (gen/forecast/, scripts/gen/
dump_forecast_latents.py; 16 x 16 tokens of 8 x 8 px, repeated 2 x 2 onto Contextformer's 32 x 32 grid of 4 x 4 px
patches) go through LayerNorm -> Linear(128, 256) and are added to every target-frame token (through the weather
embedding, which Contextformer adds after its mask token). The Linear is zero-initialised, so at step 0 the model *is* the released
Contextformer. Everything else (PVT encoder, E-OBS weather tokens, masked token modelling, cloud masking,
add_last_ndvi residual, MaskedL2NDVILoss on vegetation pixels) is the released configuration.

--train      fine-tune from the released weights (one random forecast member per cube and step); --no_latents
             trains the identical control with the latents switched off; best checkpoint on val_chopped loss.
--predict    official NetCDF predictions (<out>/<track>/<season>/<cube>.nc, ndvi_pred) = mean over the forecast
             members; --latents nw reads the no-weather forecast members instead.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import xarray as xr
from torch.utils.data import DataLoader, Dataset

REPO = Path("/home/diaa.abuhani/eojepa_third_party/greenearthnet")
CFG = REPO / "model_configs/contextformer/contextformer6M/seed=42.yaml"
CKPT = Path("/nfs-stor/diaa.abuhani/eojepa/weights/greenearthnet/model_weights/contextformer/contextformer6M/seed=42.ckpt")
GEN = Path("/nfs-stor/diaa.abuhani/eojepa/data/greenearthnet")
FC = Path("/nfs-stor/diaa.abuhani/eojepa/gen/forecast")
CTX, TGT = 10, 20

from earthnet_models_pytorch.data.en21x_data import EarthNet2021XDataset  # noqa: E402
from earthnet_models_pytorch.model.contextformer import ContextFormer  # noqa: E402
from earthnet_models_pytorch.task import SpatioTemporalTask  # noqa: E402
from earthnet_models_pytorch.utils import parse_setting  # noqa: E402


class CFDecoder(ContextFormer):
    """ContextFormer whose target-frame image tokens also receive our projected forecast latents (data["lat"])."""

    def __init__(self, hparams, lat_dim: int = 128):
        super().__init__(hparams)
        self.lat_norm = nn.LayerNorm(lat_dim)
        self.lat_proj = nn.Linear(lat_dim, self.hparams.n_hidden)
        nn.init.zeros_(self.lat_proj.weight); nn.init.zeros_(self.lat_proj.bias)
        self.use_latents = True
        self._lat = None
        # inject through the weather embedding: ContextFormer.forward computes it once and adds it to the image tokens
        # *after* the mask token has replaced the target-frame image embeddings (a hook on embed_images would be
        # overwritten by the mask token at test time)
        self.embed_weather.register_forward_hook(self._add_latents)

    def _add_latents(self, module, inp, out):
        if not self.use_latents or self._lat is None:
            return out
        lat = self._lat                                                    # (B, 20, 256, 128)
        B, T = lat.shape[:2]
        g = int(round((out.shape[0] // B) ** 0.5))                         # 32
        r = g // 16
        z = lat.reshape(B, T, 16, 16, -1).repeat_interleave(r, 2).repeat_interleave(r, 3)
        z = z.permute(0, 2, 3, 1, 4).reshape(B * g * g, T, -1)            # patch order of PVT_embed: (b, h, w)
        add = self.lat_proj(self.lat_norm(z.to(out.dtype)))
        out = out.clone()
        out[:, CTX:CTX + T] = out[:, CTX:CTX + T] + add
        return out

    def forward(self, data, pred_start: int = 0, preds_length=None):
        self._lat = data.get("lat")
        return super().forward(data, pred_start=pred_start, preds_length=preds_length)


class WithLatents(Dataset):
    """Released GreenEarthNet dataset + our forecast latents of the same cube (member: random | int | 'all')."""

    def __init__(self, track: str, lat_split: str, kind: str, member="random", fast=False):
        self.ds = EarthNet2021XDataset(GEN / track, dl_cloudmask=True, allow_fastaccess=fast)
        names = json.loads((FC / f"{lat_split}_names.json").read_text())
        self.row = {n: i for i, n in enumerate(names)}
        self.lat = np.load(FC / f"{lat_split}_{kind}.npy", mmap_mode="r")
        self.member, self.track = member, track

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        d = self.ds[i]
        rel = str(Path(d["filepath"]).relative_to(GEN / self.track))
        z = self.lat[self.row[rel]]                                        # (M, 20, 256, 128)
        if self.member == "random":
            z = z[random.randrange(z.shape[0])]
        elif self.member != "all":
            z = z[int(self.member)]
        d["lat"] = torch.from_numpy(np.asarray(z, dtype=np.float32))
        return d


def build(no_latents: bool):
    s = parse_setting(str(CFG), track="val_chopped")
    mp = ContextFormer.add_model_specific_args(ArgumentParser())
    net = CFDecoder(mp.parse_args([f"--{k}={v}" for k, v in s["Model"].items()]))
    sd = torch.load(CKPT, map_location="cpu")["state_dict"]
    missing, unexpected = net.load_state_dict({k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")},
                                              strict=False)
    assert not unexpected and set(missing) == {"lat_norm.weight", "lat_norm.bias", "lat_proj.weight",
                                                "lat_proj.bias"}, (missing, unexpected)
    net.use_latents = not no_latents
    tp = SpatioTemporalTask.add_task_specific_args(ArgumentParser())
    task = SpatioTemporalTask(model=net, hparams=tp.parse_args([f"--{k}={v}" for k, v in s["Task"].items()]))
    return task, net


def to_dev(d, dev):
    out = {}
    for k, v in d.items():
        if torch.is_tensor(v):
            out[k] = v.to(dev, non_blocking=True)
        elif isinstance(v, list) and v and torch.is_tensor(v[0]):
            out[k] = [x.to(dev, non_blocking=True) for x in v]
        else:
            out[k] = v
    return out


@torch.no_grad()
def val_loss(task, dl, dev, max_batches):
    task.eval()
    tot, n = 0.0, 0
    for k, b in enumerate(dl):
        if k >= max_batches:
            break
        b = to_dev(b, dev)
        preds, aux = task(b, pred_start=CTX, preds_length=TGT)
        loss, _ = task.loss(preds, b, aux)
        tot += loss.item(); n += 1
    task.train()
    return tot / max(n, 1)


def train(a):
    dev = torch.device("cuda")
    task, net = build(a.no_latents)
    task.to(dev).train()
    run = Path(a.run); run.mkdir(parents=True, exist_ok=True)
    tr = DataLoader(WithLatents("train", "train", "w"), batch_size=a.batch_size, shuffle=True, drop_last=True,
                    num_workers=a.workers, persistent_workers=True, pin_memory=True)
    va = DataLoader(WithLatents("val_chopped", "val_chopped", "w", member=0), batch_size=a.batch_size,
                    num_workers=a.workers)
    new = [p for n_, p in net.named_parameters() if n_.startswith("lat_")]
    old = [p for n_, p in net.named_parameters() if not n_.startswith("lat_")]
    opt = torch.optim.AdamW([{"params": old, "lr": a.lr}, {"params": new, "lr": a.lr_new}], weight_decay=0.01)
    log = open(run / "log.jsonl", "a")
    best = val_loss(task, va, dev, a.val_batches)
    rec = {"step": 0, "val_loss": best, "no_latents": a.no_latents}
    print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
    step, t0 = 0, time.time()
    while step < a.steps:
        for b in tr:
            b = to_dev(b, dev)
            preds, aux = task(b)
            loss, _ = task.loss(preds, b, aux, current_step=step)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 50 == 0:
                rec = {"step": step, "loss": loss.item(), "min": round((time.time() - t0) / 60, 1)}
                print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            if step % a.val_every == 0 or step >= a.steps:
                v = val_loss(task, va, dev, a.val_batches)
                rec = {"step": step, "val_loss": v, "best": min(best, v), "min": round((time.time() - t0) / 60, 1)}
                print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
                if v < best:
                    best = v
                    torch.save({"state_dict": net.state_dict(), "step": step, "val_loss": v,
                                "no_latents": a.no_latents}, run / "best.pt")
            if step >= a.steps or (time.time() - t0) / 3600 > a.budget_h:
                return


@torch.no_grad()
def predict(a):
    dev = torch.device("cuda")
    task, net = build(a.no_latents)
    ck = torch.load(Path(a.run) / "best.pt", map_location="cpu")
    net.load_state_dict(ck["state_dict"]); task.to(dev).eval()
    print(f"{a.run} step {ck['step']} val_loss {ck['val_loss']:.5f} no_latents {ck['no_latents']}", flush=True)
    for track in a.tracks:
        ds = WithLatents(track, track, a.latents, member="all")
        dl = DataLoader(ds, batch_size=a.batch_size, num_workers=a.workers)
        out, t0 = Path(a.out) / track, time.time()
        for b in dl:
            b = to_dev(b, dev)
            lat = b["lat"]                                                 # (B, M, 20, 256, 128)
            M = lat.shape[1] if not a.no_latents else 1
            acc = 0
            for m in range(M):
                b["lat"] = lat[:, m]
                preds, _ = task(b, pred_start=CTX, preds_length=TGT)      # (B, 20, 1, H, W)
                acc = acc + preds[:, :, 0]
            ndvi = (acc / M).cpu().numpy()
            for j, fp in enumerate(b["filepath"]):
                targ = xr.open_dataset(fp)
                t = targ.time.isel(time=slice(4, None, 5)).isel(time=slice(CTX, CTX + TGT))
                dst = out / Path(fp).parent.name / Path(fp).name
                dst.parent.mkdir(parents=True, exist_ok=True)
                xr.Dataset({"ndvi_pred": (("time", "lat", "lon"), ndvi[j])},
                           coords={"time": t.values, "lat": targ.lat.values, "lon": targ.lon.values}
                           ).to_netcdf(dst, encoding={"ndvi_pred": {"dtype": "float32"}})
        print(f"{track}: {len(ds)} cubes, {(time.time() - t0) / 60:.1f} min -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--no_latents", action="store_true", help="control: identical model/training, latents off")
    ap.add_argument("--run", default="/nfs-stor/diaa.abuhani/eojepa/runs/cf_decoder")
    ap.add_argument("--out", default="/nfs-stor/diaa.abuhani/eojepa/preds/cf_decoder")
    ap.add_argument("--tracks", nargs="+", default=["val_chopped", "ood-t_chopped", "ood-s_chopped", "ood-st_chopped"])
    ap.add_argument("--latents", default="w", choices=["w", "nw"])
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--budget_h", type=float, default=5.5)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lr_new", type=float, default=5e-4)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--val_batches", type=int, default=60)
    a = ap.parse_args()
    for k in [k for k in os.environ if k.startswith("SLURM")]:
        del os.environ[k]
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    if a.train:
        train(a)
    if a.predict:
        predict(a)


if __name__ == "__main__":
    main()
