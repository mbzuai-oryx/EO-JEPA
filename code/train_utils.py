"""Shared training utilities: config, data loaders, schedules, checkpoints, logging."""
from __future__ import annotations

import json
import math
import os
import random
import resource
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

from data.cubes import train_val_split
from data.earthnet2021 import EarthNet2021


def load_config(path: str, overrides: list[str]) -> dict:
    """YAML config + dotted CLI overrides, e.g. optim.lr=1e-4 data.limit_train=16."""
    cfg = yaml.safe_load(open(path))
    for o in overrides:
        k, v = o.split("=", 1)
        d = cfg
        *parents, leaf = k.split(".")
        for p in parents:
            d = d.setdefault(p, {})
        d[leaf] = yaml.safe_load(v)
    return cfg


def seed_all(s: int):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def make_loaders(cfg: dict):
    d = cfg["data"]
    if d.get("dataset") == "greenearthnet":    # GreenEarthNet-v1: official train / val_chopped (data/gen_v1.py)
        from data.gen_v1 import GenV1
        ds_tr = GenV1("train", tessera=bool(d.get("tessera")), limit=d.get("limit_train", 0))
        ds_val = GenV1(d.get("val_split", "val_chopped"), tessera=bool(d.get("tessera")), limit=d.get("limit_val", 0))
        nw = d.get("workers", 8)
        return (DataLoader(ds_tr, batch_size=cfg["optim"]["batch_size"], shuffle=True, drop_last=True, num_workers=nw,
                           pin_memory=True, persistent_workers=nw > 0),
                DataLoader(ds_val, batch_size=cfg["optim"]["batch_size"], shuffle=False, num_workers=min(nw, d.get(
                    "val_workers", 4))))
    tr, val = train_val_split(d["root"], d.get("val_frac", 0.02))
    if d.get("limit_train"):
        tr = tr[: d["limit_train"]]
    if d.get("limit_val"):
        val = val[: d["limit_val"]]
    tes = d.get("tessera")
    meso, era = d.get("meso", False), d.get("era5land")
    vl = d.get("vae_latents")
    ds_tr = EarthNet2021(tr, d["stats"], d["weather"], tes, meso, era, vae_latents=vl, anchors=d.get("anchors"))
    ds_val = EarthNet2021(val, d["stats"], d["weather"], tes, meso, era, vae_latents=vl, anchors=d.get("anchors"))
    nw = d.get("workers", 8)
    sampler = None
    if d.get("anchor_sample_frac"):            # oversample cubes with a prior-year anchor to this share of each epoch
        has = (ds_tr.anc["row"][ds_tr.a_idx] >= 0).any(1)
        f = d["anchor_sample_frac"]
        w = np.where(has, f / max(has.sum(), 1), (1 - f) / max((~has).sum(), 1))
        sampler = WeightedRandomSampler(torch.from_numpy(w), num_samples=len(ds_tr), replacement=True)
    dl_tr = DataLoader(ds_tr, batch_size=cfg["optim"]["batch_size"], shuffle=sampler is None, sampler=sampler,
                       drop_last=True, num_workers=nw, pin_memory=True, persistent_workers=nw > 0)
    # validation workers are short-lived and few, so they don't sit in host RAM next to the train workers
    dl_val = DataLoader(ds_val, batch_size=cfg["optim"]["batch_size"], shuffle=False, drop_last=False,
                        num_workers=min(nw, d.get("val_workers", 4)), pin_memory=False, persistent_workers=False)
    return dl_tr, dl_val


def to_device(batch: dict, dev) -> dict:
    return {k: v.to(dev, non_blocking=True) for k, v in batch.items()}


def cosine_lr(step: int, total: int, warmup: int, peak: float, final: float) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return final + 0.5 * (peak - final) * (1 + math.cos(math.pi * p))


def param_groups(named_params, wd: float, lr_scale: dict[str, float] | None = None):
    """AdamW groups: no weight decay on biases / norms / 1-d params; optional per-prefix LR scale."""
    groups: dict[tuple, dict] = {}
    for n, p in named_params:
        if not p.requires_grad:
            continue
        scale = 1.0
        for pref, s in (lr_scale or {}).items():
            if n.startswith(pref):
                scale = s
        no_wd = p.ndim <= 1 or n.endswith(".bias") or "mask_tokens" in n or "gates" in n
        key = (scale, no_wd)
        g = groups.setdefault(key, {"params": [], "lr_scale": scale, "weight_decay": 0.0 if no_wd else wd})
        g["params"].append(p)
    return list(groups.values())


def set_lr(opt, lr: float):
    for g in opt.param_groups:
        g["lr"] = lr * g.get("lr_scale", 1.0)


def count_params(m: torch.nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad or not trainable_only)


class Logger:
    def __init__(self, run_dir: Path):
        self.f = open(run_dir / "log.jsonl", "a")
        self.t0 = time.time()

    def log(self, **kw):
        kw["time_min"] = round((time.time() - self.t0) / 60, 2)
        self.f.write(json.dumps(kw) + "\n"); self.f.flush(); os.fsync(self.f.fileno())
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # GB, main process peak
        print(" ".join(f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}" for k, v in kw.items())
              + f" host_rss_gb={rss:.1f}", flush=True)


def save_ckpt(path: Path, **state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def time_left_ok(start: float, budget_h: float, margin_min: float = 20) -> bool:
    """Stop cleanly before the Slurm walltime so the resume checkpoint is complete."""
    return (time.time() - start) < budget_h * 3600 - margin_min * 60
