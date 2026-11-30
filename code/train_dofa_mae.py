"""Continued DOFA MAE pretraining on EarthNet2021 frames (encoder adaptation for the DOFA world model; see
models/dofa_mae.py for the objective). Frames: mostly cloud-free frames (>= min_valid of pixels valid) of the
training cubes, up to frames_per_cube per cube per step; the 2% validation cubes are held out.
Schedule: the released MAE decoder barely reconstructs EN21 frames (step-0 loss ~ no-skill level), so it is first
trained alone with the encoder frozen (decoder_only_steps), then encoder and decoder are trained jointly, the
encoder at enc_lr_scale x the decoder LR, ramped in linearly over enc_ramp_steps - so an untrained decoder never
pushes large gradients into the pretrained encoder.
Validation: masked-reconstruction loss (fixed masks) and feature drift = mean cosine similarity between the
adapted and the original DOFA encoder's patch tokens on held-out frames.
Outputs: runs/<dir>/encoder_final.pth (end of schedule, used downstream), encoder_best.pth (best val loss),
last.pt (resumable); encoders are saved in the DOFA release format, loadable by models/encoder_dofa.DOFAEncoder.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from models.dofa_mae import DOFAMAE
from train_utils import (Logger, cosine_lr, count_params, load_config, make_loaders, param_groups, save_ckpt,
                         seed_all, time_left_ok, to_device)


def pick_frames(b, min_valid: float, per_cube: int, cap: int, gen=None):
    """Clear frames from a batch of cubes: (N, 4, H, W) video, (N, H, W) valid."""
    frac = b["valid"].float().mean((2, 3))                                          # (B, T)
    score = torch.rand(frac.shape, device=frac.device, generator=gen) if gen is None else \
        torch.arange(frac.size(1), device=frac.device).float().expand_as(frac).neg()  # val: earliest frames
    score = torch.where(frac >= min_valid, score + 10, score - 10)
    idx = score.topk(per_cube, 1).indices                                           # (B, K)
    ok = torch.gather(frac, 1, idx) >= min_valid
    bi = torch.arange(frac.size(0), device=frac.device)[:, None].expand_as(idx)
    bi, ti = bi[ok][:cap], idx[ok][:cap]
    return b["video"][bi, ti], b["valid"][bi, ti]


@torch.no_grad()
def evaluate(mae, dl, cfg, dev, ref):
    mae.eval()
    g = torch.Generator(device=dev); g.manual_seed(0)
    tot, n, sims, k = 0.0, 0, 0.0, 0
    torch.manual_seed(0)                                                            # fixed masks
    for i, b in enumerate(dl):
        b = to_device(b, dev)
        x, v = pick_frames(b, cfg["data"]["min_valid"], cfg["data"]["frames_per_cube"], 10 ** 6, gen=g)
        if x.size(0) == 0:
            continue
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tot += mae(x, v, cfg["mae"]["mask_ratio"]).item() * x.size(0)
            if i < len(ref):
                f = mae.features(x[: ref[i].size(0)])
                sims += F.cosine_similarity(f.float(), ref[i].float(), dim=-1).mean().item(); k += 1
        n += x.size(0)
    mae.train()
    return {"val_mae_loss": tot / max(n, 1), "feature_cos_to_original": sims / max(k, 1), "val_frames": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dofa_mae.yaml")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    seed_all(cfg["run"]["seed"])
    run = Path(cfg["run"]["dir"]); run.mkdir(parents=True, exist_ok=True)
    log = Logger(run)
    dev = torch.device("cuda")
    start = time.time()
    mae = DOFAMAE(cfg["mae"]["init_ckpt"]).to(dev)

    o, mc = cfg["optim"], cfg["mae"]
    groups = param_groups(mae.named_parameters(), o["wd"], {"enc.": mc["enc_lr_scale"]})
    for g in groups:
        g["is_enc"] = g["lr_scale"] == mc["enc_lr_scale"] and mc["enc_lr_scale"] != 1.0
    assert any(g["is_enc"] for g in groups)
    opt = torch.optim.AdamW(groups, lr=o["lr"], betas=(0.9, 0.95))
    step, best = 0, float("inf")
    ck = run / "last.pt"
    if ck.exists():
        s = torch.load(ck, map_location="cpu")
        mae.load_state_dict(s["mae"], strict=False); opt.load_state_dict(s["opt"]); step = s["step"]; best = s["best"]
        log.log(event="resume", step=step)
    else:
        log.log(event="start", params=count_params(mae, trainable_only=True), cfg=cfg)
    dl_tr, dl_val = make_loaders(cfg)

    # reference features of the ORIGINAL encoder on held-out frames (first ref_batches val batches)
    ref = []
    with torch.no_grad():
        orig = DOFAMAE(cfg["mae"]["init_ckpt"]).to(dev).eval()
        g = torch.Generator(device=dev); g.manual_seed(0)
        for i, b in enumerate(dl_val):
            if i >= cfg["run"]["ref_batches"]:
                break
            b = to_device(b, dev)
            x, _ = pick_frames(b, cfg["data"]["min_valid"], cfg["data"]["frames_per_cube"], 10 ** 6, gen=g)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ref.append(orig.features(x).half() if x.size(0) else torch.empty(0, 256, 768, device=dev))
        del orig
    log.log(event="data", n_train_cubes=len(dl_tr.dataset), n_val_cubes=len(dl_val.dataset),
            ref_frames=sum(r.size(0) for r in ref))
    if step == 0:
        v = evaluate(mae, dl_val, cfg, dev, ref)
        log.log(step=0, **v)

    r, total = cfg["run"], o["total_steps"]
    stop = False
    while step < total and not stop:
        for b in dl_tr:
            b = to_device(b, dev)
            x, v = pick_frames(b, cfg["data"]["min_valid"], cfg["data"]["frames_per_cube"], cfg["data"]["max_frames"])
            if x.size(0) < 8:
                continue
            lr = cosine_lr(step, total, o["warmup"], o["lr"], o["final_lr"])
            enc_on = step >= mc["decoder_only_steps"]
            ramp = min(1.0, (step - mc["decoder_only_steps"] + 1) / mc["enc_ramp_steps"]) if enc_on else 0.0
            for p_ in mae.enc.parameters():
                p_.requires_grad_(enc_on)
            mae.enc.pos_embed.requires_grad_(False)
            for g in opt.param_groups:
                g["lr"] = lr * g["lr_scale"] * (ramp if g["is_enc"] else 1.0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = mae(x, v, cfg["mae"]["mask_ratio"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(mae.parameters(), o["clip"])
            opt.step()
            step += 1
            if step % r["log_every"] == 0 or step == 1:
                log.log(step=step, loss=loss.item(), frames=x.size(0), lr=lr, enc_lr_frac=ramp * mc["enc_lr_scale"],
                        grad_norm=gn.item(),
                        mem_gb=torch.cuda.max_memory_allocated() / 1e9)
            last = step >= total or not time_left_ok(start, r["budget_h"])
            if step % r["val_every"] == 0 or last:
                vv = evaluate(mae, dl_val, cfg, dev, ref)
                is_best = vv["val_mae_loss"] < best
                best = min(best, vv["val_mae_loss"])
                log.log(step=step, best_val=best, **vv)
                save_ckpt(ck, mae=mae.state_dict(), opt=opt.state_dict(), step=step, best=best, cfg=cfg)
                if is_best:
                    torch.save({"model": mae.encoder_state_dict(), "step": step}, run / "encoder_best.pth")
            if last:
                stop = True
                break
    if step >= total:
        torch.save({"model": mae.encoder_state_dict(), "step": step}, run / "encoder_final.pth")
    log.log(event="end", step=step, best_val=best, done=step >= total)


if __name__ == "__main__":
    main()
