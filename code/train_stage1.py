"""Stage 1: continue V-JEPA 2 pretraining on EarthNet2021 (encoder adaptation).

Context encoder sees the tokens outside V-JEPA 2 multi-block masks; the EMA target encoder sees the full
30-frame clip; the predictor regresses layer-normed target features at masked positions. L1 loss over
cloud-free target tokens only. Two mask generators per step (short- and long-range), as in V-JEPA 2.
"""
from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from models.encoder import load_pretrained
from models.masking import GENERATORS, multiblock_masks, token_valid
from models.predictor import JEPAPredictor
from train_utils import (Logger, cosine_lr, count_params, load_config, make_loaders, param_groups, save_ckpt,
                         seed_all, set_lr, time_left_ok, to_device)


def masked_l1(pred, y, w):
    return ((pred - y).abs().mean(-1) * w).sum() / w.sum().clamp(min=1)


def gather(x, idx):
    return torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, x.size(-1)) if x.dim() == 3 else idx)


def jepa_loss(enc, tgt_enc, pred, batch, cfg, gen=None):
    video = batch["video"]
    B = video.size(0)
    tv = token_valid(batch["valid"], min_frac=cfg["loss"]["token_valid_frac"]).float()
    with torch.no_grad():
        y_full = F.layer_norm(tgt_enc(video), (tgt_enc.dim,))
    losses, stats = [], {}
    for gi, g in enumerate(GENERATORS):
        ctx_idx, tgt_idx = multiblock_masks(B, gen=gen, **g)
        ctx_idx, tgt_idx = ctx_idx.to(video.device), tgt_idx.to(video.device)
        p = pred(enc(video, ctx_idx), ctx_idx, tgt_idx, mask_index=gi)
        losses.append(masked_l1(p.float(), gather(y_full, tgt_idx).float(), gather(tv, tgt_idx)))
        stats[f"n_ctx{gi}"] = ctx_idx.size(1)
    stats["tgt_std"] = y_full.float().std(1).mean().item()   # collapse diagnostic (per-dim std over tokens)
    stats["valid_frac"] = tv.mean().item()
    return sum(losses) / len(losses), stats


@torch.no_grad()
def evaluate(enc, tgt_enc, pred, dl, cfg, dev):
    enc.eval(); pred.eval()
    gen = torch.Generator().manual_seed(0)  # identical masks every evaluation
    tot, n = 0.0, 0
    for i, b in enumerate(dl):
        if cfg["run"].get("val_batches") and i >= cfg["run"]["val_batches"]:
            break
        b = to_device(b, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l, _ = jepa_loss(enc, tgt_enc, pred, b, cfg, gen)
        tot += l.item() * b["video"].size(0); n += b["video"].size(0)
    enc.train(); pred.train()
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage1.yaml")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    seed_all(cfg["run"]["seed"])
    run = Path(cfg["run"]["dir"]); run.mkdir(parents=True, exist_ok=True)
    log = Logger(run)
    dev = torch.device("cuda")
    start = time.time()

    m = cfg["model"]
    enc, pred_sd, vcfg = load_pretrained(m["pretrained"], patch=m["patch"], grad_ckpt=m["grad_ckpt"])
    pred = JEPAPredictor(vcfg, pred_sd, grad_ckpt=m["grad_ckpt"])
    tgt_enc = copy.deepcopy(enc).eval()
    for p in tgt_enc.parameters():
        p.requires_grad_(False)
    enc.to(dev); pred.to(dev); tgt_enc.to(dev)

    o = cfg["optim"]
    named = [("enc." + n, p) for n, p in enc.named_parameters()] + [("pred." + n, p) for n, p in pred.named_parameters()]
    opt = torch.optim.AdamW(param_groups(named, o["wd"], {"pred.": o["pred_lr_scale"],
                                                          "enc.enc.embeddings.": o["patch_lr_scale"]}),
                            lr=o["lr"], betas=(0.9, 0.999), eps=1e-8)

    step = 0
    ck = run / "last.pt"
    best = float("inf")
    if ck.exists():
        s = torch.load(ck, map_location="cpu")
        enc.load_state_dict(s["enc"]); tgt_enc.load_state_dict(s["tgt_enc"]); pred.load_state_dict(s["pred"])
        opt.load_state_dict(s["opt"]); step = s["step"]; best = s.get("best", best)
        log.log(event="resume", step=step)
    else:
        log.log(event="start", enc_params=count_params(enc), pred_params=count_params(pred),
                tokens=vcfg.crop_size // vcfg.patch_size, cfg=cfg)

    dl_tr, dl_val = make_loaders(cfg)
    log.log(event="data", n_train=len(dl_tr.dataset), n_val=len(dl_val.dataset))
    r = cfg["run"]
    total = o["total_steps"]
    stop = False
    while step < total and not stop:
        for b in dl_tr:
            b = to_device(b, dev)
            lr = cosine_lr(step, total, o["warmup"], o["lr"], o["final_lr"])
            set_lr(opt, lr)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, st = jepa_loss(enc, tgt_enc, pred, b, cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(pred.parameters()), o["clip"])
            opt.step()
            mom = cfg["ema"]["start"] + (cfg["ema"]["end"] - cfg["ema"]["start"]) * step / total
            with torch.no_grad():
                torch._foreach_lerp_(list(tgt_enc.parameters()), list(enc.parameters()), 1 - mom)
            step += 1
            if step % r["log_every"] == 0 or step == 1:
                log.log(step=step, loss=loss.item(), lr=lr, grad_norm=gn.item(), ema=mom,
                        mem_gb=torch.cuda.max_memory_allocated() / 1e9, **st)
            last = step >= total or not time_left_ok(start, r["budget_h"])
            if step % r["val_every"] == 0 or last:
                v = evaluate(enc, tgt_enc, pred, dl_val, cfg, dev)
                is_best = v < best
                best = min(best, v)
                log.log(step=step, val_loss=v, best_val=best)
                state = dict(enc=enc.state_dict(), tgt_enc=tgt_enc.state_dict(), pred=pred.state_dict(),
                             opt=opt.state_dict(), step=step, best=best, cfg=cfg, vjepa_cfg=vcfg.to_dict())
                save_ckpt(ck, **state)
                if is_best:
                    save_ckpt(run / "best.pt", **{k: v_ for k, v_ in state.items() if k != "opt"})
            if last:
                stop = True
                break
    log.log(event="end", step=step, best_val=best, done=step >= total)


if __name__ == "__main__":
    main()
