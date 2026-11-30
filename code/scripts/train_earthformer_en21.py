"""Retrain Earthformer (Gao et al., NeurIPS 2022) on EarthNet2021 with its released recipe, because the public
checkpoint is no longer downloadable (S3 bucket returns 403). The resulting model is "Earthformer (our reproduction)".

Recipe = scripts/cuboid_transformer/earthnet_w_meso/{train_cuboid_earthnet.py, earthformer_earthnet_v1.yaml} at commit
7732b03, without PyTorch Lightning:
  model     CuboidTransformerAuxModel, config as in scripts/earthformer_en21.py (defaults + v1 yaml)
  data      EarthNet2021 train cubes; highresdynamic channels [B, G, R, NIR, mask] (indices 0-3, 6), NaN -> 0, clipped to
            [0, 1]; aux = [highresstatic, mesodynamic, mesostatic] interpolated (nearest) to (30, 128, 128);
            data_aug_mode null (no augmentation), as EarthNet2021TrainDataset with the v1 yaml
  split     10 % random validation split (theirs is unseeded; ours is seed 0, cube list saved)
  loss      MSE on the 20 target frames, masked by (1 - mask)
  optim     AdamW lr 5e-4, wd 1e-5 (no decay for LayerNorm weights and biases), total batch 32 (micro-batch x accum),
            linear warm-up over 20 % of the steps from 0, then cosine to 1e-3 x lr; 200 epochs max; fp32 (TF32 allowed)
  select    validation every 5 epochs with loss = -ENS (EarthNet toolkit per cube, harmonic mean of component means,
            eval/eowm_ens.WindowENS, the computation of their EarthNet2021ScoreUpdateWithoutCompute); keep the best;
            early stop after 5 validations without improvement
Resumable (last.pt); stops cleanly at --budget_h so a Slurm time limit never kills it mid-step.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.earthformer_en21 import build_model, forward, model_config, predict  # noqa: E402  (sets sys.path for earthformer)
from data.cubes import list_cubes  # noqa: E402
from eval.eowm_ens import WindowENS  # noqa: E402
from einops import rearrange  # noqa: E402


class TrainCubes(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        z = np.load(self.paths[i])
        hrd = z["highresdynamic"].astype(np.float32)[:, :, [0, 1, 2, 3, 6], :]            # B, G, R, NIR, mask (1 = bad)
        hrd = np.clip(np.nan_to_num(hrd, nan=0.0, posinf=1.0, neginf=0.0), 0, 1)
        return {"highresdynamic": torch.from_numpy(rearrange(hrd, "h w c t -> t h w c")),
                "highresstatic": torch.from_numpy(rearrange(np.nan_to_num(z["highresstatic"].astype(np.float32)), "h w c -> c h w")),
                "mesodynamic": torch.from_numpy(rearrange(np.nan_to_num(z["mesodynamic"].astype(np.float32)), "h w c t -> t h w c")),
                "mesostatic": torch.from_numpy(rearrange(np.nan_to_num(z["mesostatic"].astype(np.float32)), "h w c -> c h w"))}


def param_groups(model, wd):
    def names(mod, prefix=""):
        out = []
        for n, ch in mod.named_children():
            if not isinstance(ch, nn.LayerNorm):
                out += names(ch, f"{prefix}{n}.")
        out += [f"{prefix}{k}" for k in mod._parameters.keys()]
        return out
    decay = {n for n in names(model) if "bias" not in n}
    return [{"params": [p for n, p in model.named_parameters() if n in decay], "weight_decay": wd},
            {"params": [p for n, p in model.named_parameters() if n not in decay], "weight_decay": 0.0}]


def lr_factor(step, total, warmup, min_ratio=1e-3):
    if step <= warmup:
        return step / max(warmup, 1)                                     # warm-up from warmup_min_lr_ratio = 0
    p = (step - warmup) / max(total - warmup, 1)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))


@torch.no_grad()
def validate(model, dl, dev, limit=0):
    model.eval()
    ens, mse, n = WindowENS(), 0.0, 0
    for k, b in enumerate(dl):
        if limit and k >= limit:
            break
        b = {key: v.to(dev, non_blocking=True) for key, v in b.items()}
        pred = predict(model, b)
        tgt, mask = b["highresdynamic"][:, 10:, ..., :4], b["highresdynamic"][:, 10:, ..., 4:5]
        mse += float(F.mse_loss(pred * (1 - mask), tgt * (1 - mask))) * pred.size(0); n += pred.size(0)
        for p, t, m in zip(pred.cpu(), tgt.cpu(), mask.cpu()):
            # WindowENS takes (C, T, H, W) and a validity mask (1, T, H, W) with 1 = valid
            ens.update(p.permute(3, 0, 1, 2), t.permute(3, 0, 1, 2), (1 - m).permute(3, 0, 1, 2))
    model.train()
    return {"val_mse": mse / max(n, 1), **{f"val_{k}": v for k, v in ens.compute().items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/nfs-stor/diaa.abuhani/eojepa/data/earthnet2021")
    ap.add_argument("--out", default="/nfs-stor/diaa.abuhani/eojepa/experiments/earthformer_repro")
    ap.add_argument("--micro_batch", type=int, default=2)
    ap.add_argument("--total_batch", type=int, default=32)
    ap.add_argument("--max_epochs", type=int, default=200)
    ap.add_argument("--val_every", type=int, default=5)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--budget_h", type=float, default=23.0, help="wall-clock hours for this job")
    ap.add_argument("--max_gpu_h", type=float, default=120.0, help="hard cap on GPU-hours summed over all resumes")
    ap.add_argument("--bench_steps", type=int, default=0, help="throughput test: run this many steps, report, exit")
    ap.add_argument("--val_limit", type=int, default=0, help="debug: validation batches")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t_start = time.time()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        print(f"{out}/DONE exists: {(out / 'DONE').read_text()}", flush=True)
        return
    log = open(out / "log.jsonl", "a")
    def L(**kw):
        kw["time_min"] = round((time.time() - t_start) / 60, 2)
        log.write(json.dumps(kw) + "\n"); log.flush(); print(json.dumps(kw), flush=True)

    cubes = list_cubes("train", a.root)
    perm = np.random.default_rng(a.seed).permutation(len(cubes))
    n_val = int(0.1 * len(cubes))
    val_paths, tr_paths = [cubes[i] for i in sorted(perm[:n_val])], [cubes[i] for i in sorted(perm[n_val:])]
    (out / "val_cubes.txt").write_text("\n".join(Path(p).stem for p in val_paths))
    dl = DataLoader(TrainCubes(tr_paths), batch_size=a.micro_batch, shuffle=True, drop_last=True, num_workers=a.workers,
                    pin_memory=True, persistent_workers=True)
    dl_val = DataLoader(TrainCubes(val_paths), batch_size=a.micro_batch, num_workers=4)
    accum = a.total_batch // a.micro_batch
    steps_per_epoch = len(dl) // accum
    total = steps_per_epoch * a.max_epochs
    warmup = int(round(0.2 * total))

    model = build_model(model_config()).to(dev)
    opt = torch.optim.AdamW(param_groups(model, a.wd), lr=a.lr, weight_decay=a.wd)
    epoch, step, best, bad, gpu_h0 = 0, 0, -float("inf"), 0, 0.0
    ck = out / "last.pt"
    if ck.exists():
        s = torch.load(ck, map_location="cpu")
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
        epoch, step, best, bad, gpu_h0 = s["epoch"], s["step"], s["best"], s["bad"], s.get("gpu_h", 0.0)
        L(event="resume", epoch=epoch, step=step, best=best, gpu_h=round(gpu_h0, 2))
    else:
        L(event="start", n_train=len(tr_paths), n_val=len(val_paths), steps_per_epoch=steps_per_epoch, total_steps=total,
          params_m=round(sum(p.numel() for p in model.parameters()) / 1e6, 2), args=vars(a))
    gpu_h = lambda: gpu_h0 + (time.time() - t_start) / 3600
    model.train()
    while epoch < a.max_epochs:
        t_ep, micro = time.time(), 0
        opt.zero_grad(set_to_none=True)
        for b in dl:
            b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
            pred = forward(model, b)
            seq, mask = b["highresdynamic"][..., :4], b["highresdynamic"][:, 10:, ..., 4:5]
            loss = F.mse_loss(pred * (1 - mask), seq[:, 10:] * (1 - mask))
            (loss / accum).backward()
            micro += 1
            if micro % accum:
                continue
            for g in opt.param_groups:
                g["lr"] = a.lr * lr_factor(step, total, warmup)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0:
                L(step=step, epoch=epoch, loss=round(loss.item(), 6), lr=opt.param_groups[0]["lr"],
                  s_per_step=round((time.time() - t_ep) / (micro / accum), 3), mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))
            if a.bench_steps and step >= a.bench_steps:
                sps = (time.time() - t_ep) / (micro / accum)
                L(event="bench", s_per_step=round(sps, 3), steps_per_epoch=steps_per_epoch,
                  est_gpu_h_per_epoch=round(sps * steps_per_epoch / 3600, 3),
                  est_gpu_h_200_epochs=round(sps * steps_per_epoch * a.max_epochs / 3600, 1))
                t_v, nb = time.time(), a.val_limit or 8
                v = validate(model, dl_val, dev, nb)
                sec_per_cube = (time.time() - t_v) / (nb * a.micro_batch)
                L(event="bench_val", **v, sec_per_val_cube=round(sec_per_cube, 3),
                  est_h_per_validation=round(sec_per_cube * len(val_paths) / 3600, 2))
                return
            if (time.time() - t_start) / 3600 > a.budget_h or gpu_h() > a.max_gpu_h:
                break
        if gpu_h() > a.max_gpu_h:
            L(event="gpu_cap_stop", epoch=epoch, step=step, gpu_h=round(gpu_h(), 2))
            (out / "DONE").write_text(f"gpu cap {a.max_gpu_h} h reached at epoch {epoch}, best val ENS {best}")
            break
        if (time.time() - t_start) / 3600 > a.budget_h:
            L(event="budget_stop", epoch=epoch, step=step, gpu_h=round(gpu_h(), 2))
            break
        epoch += 1
        if epoch % a.val_every == 0 or epoch == a.max_epochs:
            v = validate(model, dl_val, dev, a.val_limit)
            score = v["val_EarthNetScore"]
            if score > best:
                best, bad = score, 0
                torch.save({"model": model.state_dict(), "epoch": epoch, "step": step, **v}, out / "best.pt")
            else:
                bad += 1
            L(event="val", epoch=epoch, step=step, best=best, bad=bad, **v)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch, "step": step, "best": best,
                    "bad": bad, "gpu_h": gpu_h()}, ck)
        if bad >= a.patience:
            L(event="early_stop", epoch=epoch, best=best)
            (out / "DONE").write_text(f"early stop at epoch {epoch}, best val ENS {best}")
            break
    else:
        (out / "DONE").write_text(f"max epochs {epoch}, best val ENS {best}")
    L(event="end", epoch=epoch, step=step, best=best, gpu_h=round(gpu_h(), 2))


if __name__ == "__main__":
    main()
