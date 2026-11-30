"""Stage 2: train the forecasting predictor with the stage-1 encoder frozen.

Context = encoder(first 10 frames) -> 5 slots x 256 tokens. Targets = layer-normed encoder features of
the full 30-frame clip (stop-grad), future slots 5..14. L1 on cloud-free future tokens (+ latent-head
loss: flow matching or Laplace NLL). The encoder is the stage-1 EMA target encoder; the predictor starts from the stage-1
predictor. Validation also reports latent persistence (last context slot repeated) as a reference, since
latent L1 alone cannot show forecast skill.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from models.encoder import EOEncoder
from models.masking import token_valid
from models.predictor import EOPredictor
from train_utils import (Logger, cosine_lr, count_params, load_config, make_loaders, param_groups, save_ckpt,
                         seed_all, set_lr, time_left_ok, to_device)
from transformers import VJEPA2Config
from paths import remap

N_CTX_FRAMES = 10


def masked_l1(pred, y, w):
    return ((pred - y).abs().mean(-1) * w).sum() / w.sum().clamp(min=1)


def load_stage1(path: str):
    s = torch.load(remap(path), map_location="cpu")
    vcfg = VJEPA2Config.from_dict(s["vjepa_cfg"]); vcfg._attn_implementation = "sdpa"
    enc = EOEncoder(vcfg)
    enc.load_state_dict(s["tgt_enc"])
    pred_sd = {k[len("p."):]: v for k, v in s["pred"].items()}
    return enc, pred_sd, vcfg


@torch.no_grad()
def encode(enc, batch, cfg):
    video = batch["video"]
    y = F.layer_norm(enc(video), (enc.dim,))
    ctx = enc(video[:, :N_CTX_FRAMES])
    tv = token_valid(batch["valid"], min_frac=cfg["loss"]["token_valid_frac"]).float()
    return ctx, y, tv


def step_loss(pred, enc, batch, cfg):
    ctx, y, tv = encode(enc, batch, cfg)
    Nc = ctx.size(1)
    p, h = pred(batch, ctx, tv[:, :Nc] > 0)
    w, yf = tv[:, Nc:], y[:, Nc:]
    l1 = masked_l1(p.float(), yf.float(), w)
    out = {"l1": l1}
    if pred.latent == "flow":
        out["aux"] = pred.flow.loss(h, yf, w)
    elif pred.latent == "laplace":
        out["aux"] = pred.scale.loss(h, p, yf, w)
    return out, (ctx, y, tv, p)


@torch.no_grad()
def evaluate(pred, enc, dl, cfg, dev):
    pred.eval()
    agg = {"val_l1": 0.0, "val_l1_uncond": 0.0, "val_l1_persist": 0.0, "val_aux": 0.0}
    n = 0
    for i, b in enumerate(dl):
        if cfg["run"].get("val_batches") and i >= cfg["run"]["val_batches"]:
            break
        b = to_device(b, dev)
        B = b["video"].size(0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out, (ctx, y, tv, p) = step_loss(pred, enc, b, cfg)
            Nc = ctx.size(1)
            pu, _ = pred(b, ctx, tv[:, :Nc] > 0, use_anomaly=False)
        w, yf = tv[:, Nc:], y[:, Nc:].float()
        P = pred.P
        last = F.layer_norm(ctx[:, -P:].float(), (enc.dim,))
        persist = last.repeat(1, pred.n_fut, 1)
        agg["val_l1"] += out["l1"].item() * B
        agg["val_l1_uncond"] += masked_l1(pu.float(), yf, w).item() * B
        agg["val_l1_persist"] += masked_l1(persist, yf, w).item() * B
        agg["val_aux"] += out.get("aux", torch.zeros(())).item() * B
        n += B
    pred.train()
    agg = {k: v / max(n, 1) for k, v in agg.items()}
    agg["val_skill"] = 1 - agg["val_l1"] / agg["val_l1_persist"]
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage2.yaml")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    seed_all(cfg["run"]["seed"])
    run = Path(cfg["run"]["dir"]); run.mkdir(parents=True, exist_ok=True)
    log = Logger(run)
    dev = torch.device("cuda")
    start = time.time()

    m = cfg["model"]
    enc, pred_sd, vcfg = load_stage1(m["stage1_ckpt"])
    enc.to(dev).eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    pred = EOPredictor(vcfg, pred_sd, n_slots=15, n_ctx_slots=5, inject_every=m["inject_every"],
                       p_anom_drop=m["p_anom_drop"], latent=m["latent"], z_dim=m.get("z_dim", 32),
                       flow_width=m.get("flow_width", 512), flow_depth=m.get("flow_depth", 3),
                       grad_ckpt=m["grad_ckpt"]).to(dev)

    o = cfg["optim"]
    opt = torch.optim.AdamW(param_groups(pred.named_parameters(), o["wd"], {"cond.": o["new_lr_scale"],
                                                                             "gates": o["new_lr_scale"],
                                                                             "flow.": o["new_lr_scale"], "scale.": o["new_lr_scale"],
                                                                             "z_proj.": o["new_lr_scale"]}),
                            lr=o["lr"], betas=(0.9, 0.999))
    step, best = 0, float("inf")
    ck = run / "last.pt"
    if ck.exists():
        s = torch.load(ck, map_location="cpu")
        pred.load_state_dict(s["pred"]); opt.load_state_dict(s["opt"]); step = s["step"]; best = s.get("best", best)
        log.log(event="resume", step=step)
    else:
        log.log(event="start", enc_params_frozen=count_params(enc), pred_params=count_params(pred),
                cond_params=count_params(pred.cond),
                latent_params=count_params(getattr(pred, {"flow": "flow", "laplace": "scale"}.get(m["latent"], "none"), torch.nn.Identity())),
                cfg=cfg)

    dl_tr, dl_val = make_loaders(cfg)
    log.log(event="data", n_train=len(dl_tr.dataset), n_val=len(dl_val.dataset))
    r = cfg["run"]
    total = o["total_steps"]
    lam = cfg["loss"].get("latent_weight", 0.0)
    stop = False
    while step < total and not stop:
        for b in dl_tr:
            b = to_device(b, dev)
            lr = cosine_lr(step, total, o["warmup"], o["lr"], o["final_lr"])
            set_lr(opt, lr)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out, (_, _, tv, _) = step_loss(pred, enc, b, cfg)
                loss = out["l1"] + lam * out.get("aux", 0.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(pred.parameters(), o["clip"])
            opt.step()
            step += 1
            if step % r["log_every"] == 0 or step == 1:
                log.log(step=step, loss=loss.item(), l1=out["l1"].item(),
                        aux=out.get("aux", torch.zeros(())).item(), lr=lr, grad_norm=gn.item(),
                        gate_abs=pred.gates.abs().mean().item(), valid_frac=tv.mean().item(),
                        mem_gb=torch.cuda.max_memory_allocated() / 1e9)
            last = step >= total or not time_left_ok(start, r["budget_h"])
            if step % r["val_every"] == 0 or last:
                v = evaluate(pred, enc, dl_val, cfg, dev)
                is_best = v["val_l1"] < best
                best = min(best, v["val_l1"])
                log.log(step=step, best_val=best, **v)
                state = dict(pred=pred.state_dict(), opt=opt.state_dict(), step=step, best=best, cfg=cfg,
                             vjepa_cfg=vcfg.to_dict())
                save_ckpt(ck, **state)
                if is_best:
                    save_ckpt(run / "best.pt", **{k: v_ for k, v_ in state.items() if k != "opt"})
            if last:
                stop = True
                break
    log.log(event="end", step=step, best_val=best, done=step >= total)


if __name__ == "__main__":
    main()
