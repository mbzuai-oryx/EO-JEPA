"""Stage 2-AC: V-JEPA 2-AC-style training of the action-conditioned predictor (models/predictor_ac.py).

The stage-1 EMA encoder is frozen and encodes every 2-frame step on its own (as V-JEPA 2-AC encodes frames),
giving z (B, 15, 256, 1024), layer-normed. Loss (L1 on cloud-free target tokens only):
  teacher forcing  one block-causal pass over steps 1..14 predicts steps 2..15 from true history
  rollout          further passes where the future inputs (steps 6..14) are the previous pass's predictions,
                   predicting steps 7..15; gradients flow through all passes. loss.rollout_passes sets the number
                   of passes (default 2) or a curriculum, e.g. [2, 3, 4] over thirds of training
  + latent_weight * Laplace NLL on the teacher-forcing pass.
Validation: 10-step autoregressive rollout from the 5 context steps (the test-time procedure), latent L1 per
horizon step, latent persistence (last context step repeated), and the rollout with conditioning dropped.
Latent L1 here is in per-step feature space, so it is not comparable with stage 2's numbers; compare the
two models on ENS after the pixel read-out.
"""
from __future__ import annotations

import argparse
import copy
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import VJEPA2Config

from models.encoder_dofa import DOFA_CKPT, DOFAEncoder
from models.latent import encode_latent
from models.masking import token_valid
from models.predictor_ac import ACPredictor
from train_stage2 import load_stage1
from train_utils import (Logger, cosine_lr, count_params, load_config, make_loaders, param_groups, save_ckpt,
                         seed_all, set_lr, time_left_ok, to_device)

N_STEPS, N_CTX = 15, 5


def masked_l1(pred, y, w):
    """pred, y (..., D); w (...) float weights."""
    return ((pred - y).abs().mean(-1) * w).sum() / w.sum().clamp(min=1)


def encode_steps_grad(enc, batch, token_valid_frac, frame_agg="mean"):
    """As encode_steps, but gradients flow into the encoder's trainable blocks (fine-tuned online encoder)."""
    return encode_latent(enc, batch, token_valid_frac, frame_agg)


@torch.no_grad()
def encode_steps(enc, batch, token_valid_frac, frame_agg="mean"):
    """Per-step encoding: (B, 30, C, H, W) -> z (B, 15, 256, D) layer-normed, valid (B, 15, 256) bool
    (models/latent.py: frame pairs averaged, or cloud-weighted per token)."""
    return encode_latent(enc, batch, token_valid_frac, frame_agg)


def rollout_passes(cfg, step: int, total: int) -> int:
    """Curriculum of rollout depth: loss.rollout_passes [2, 3, 4] = 2 passes in the first third of training, 3 in
    the second, 4 in the last (an int = fixed). Pass 1 is teacher forcing; pass j feeds the future steps predicted
    by pass j-1, so pass j trains predictions made j steps deep into the autoregression."""
    sched = cfg["loss"].get("rollout_passes", 2)
    if isinstance(sched, int):
        return sched
    return sched[min(len(sched) - 1, step * len(sched) // max(total, 1))]


def vae_targets(batch, token_valid_frac):
    """Hybrid: EO-VAE tokens per step. Returns the predictor input (B, 15, 256, 2C) with cloudy frames zeroed, the
    targets (B, 15, 256, 2, C) and per-frame token weights (B, 15, 256, 2) (frame token >= token_valid_frac clear)."""
    zv = batch["vae"].float()                                           # (B, 30, 256, C)
    B, T, P, C = zv.shape
    fv = token_valid(batch["valid"], tubelet=1, min_frac=token_valid_frac).view(B, T // 2, 2, P)
    zv = zv.view(B, T // 2, 2, P, C).permute(0, 1, 3, 2, 4)
    fv = fv.permute(0, 1, 3, 2).float()
    return (zv * fv[..., None]).flatten(-2), zv, fv


def vae_l1(pv, zv, fv):
    """pv (B, S, 256, 2C) predicted EO-VAE tokens; zv (B, S, 256, 2, C); fv (B, S, 256, 2)."""
    d = (pv.float().view(zv.shape) - zv).abs().mean(-1)
    return (d * fv).sum() / fv.sum().clamp(min=1)


def flow_loss(pred, h, zvt, fv, rows: int):
    """Flow-matching loss of the probabilistic EO-VAE head on (a random subset of) steps: h (B, S, 256, d),
    zvt (B, S, 256, 2, C) targets, fv (B, S, 256, 2) per-frame validity."""
    h, x1 = h.flatten(0, 1), zvt.flatten(0, 1).flatten(-2)
    w = fv.flatten(0, 1)[..., None].expand(-1, -1, -1, zvt.size(-1)).flatten(-2)          # (N, 256, 2C)
    keep = w.flatten(1).sum(1) > 0
    idx = torch.nonzero(keep).squeeze(1)
    idx = idx[torch.randperm(len(idx), device=idx.device)[:rows]]
    return pred.flow.loss(h[idx].float(), x1[idx].float(), w[idx].float())


def step_loss(pred, z, tv, batch, lam, z_tgt=None, passes: int = 2, vae=None, vae_weight: float = 1.0,
              flow_weight: float = 1.0, flow_rows: int = 64):
    """z: input step latents; z_tgt: target latents (EMA encoder when the encoder is fine-tuned; else z).
    passes - 1 rollout passes follow teacher forcing; the rollout loss is their mean.
    vae = vae_targets(...) for the hybrid model: the EO-VAE tokens are fed and predicted alongside z, and their L1
    (teacher forcing + rollout passes) is added with vae_weight."""
    y = z if z_tgt is None else z_tgt
    w = tv.float()
    hy = vae is not None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if hy:
            zin, zvt, fv = vae
            p_tf, h, pv_tf = pred(batch, z[:, :-1], tv[:, :-1], zv=zin[:, :-1])
        else:
            p_tf, h = pred(batch, z[:, :-1], tv[:, :-1])                   # predicts steps 2..15
        l_tf = masked_l1(p_tf.float(), y[:, 1:], w[:, 1:])
        v_roll = torch.cat([tv[:, :N_CTX], torch.ones_like(tv[:, N_CTX:-1])], 1)
        p_prev, l_ro, lv_ro, lf = p_tf, [], [], []
        pv_prev = pv_tf if hy else None
        fl = hy and pred.flow is not None
        if fl:
            lf.append(flow_loss(pred, h, zvt[:, 1:], fv[:, 1:], flow_rows))
        for _ in range(passes - 1):
            z_roll = torch.cat([z[:, :N_CTX], p_prev[:, N_CTX - 1:-1].to(z.dtype)], 1)   # true 1..5, predicted 6..14
            if hy:
                zv_roll = torch.cat([zin[:, :N_CTX], pv_prev[:, N_CTX - 1:-1].to(zin.dtype)], 1)
                p_prev, h_ro, pv_prev = pred(batch, z_roll, v_roll, zv=zv_roll)
                if fl:                         # the head also learns the distributions seen deep in the rollout
                    lf.append(flow_loss(pred, h_ro[:, N_CTX:], zvt[:, N_CTX + 1:], fv[:, N_CTX + 1:], flow_rows))
                lv_ro.append(vae_l1(pv_prev[:, N_CTX:], zvt[:, N_CTX + 1:], fv[:, N_CTX + 1:]))
            else:
                p_prev, _ = pred(batch, z_roll, v_roll)
            l_ro.append(masked_l1(p_prev[:, N_CTX:].float(), y[:, N_CTX + 1:], w[:, N_CTX + 1:]))
        l_ro = torch.stack(l_ro)
        out = {"l1_tf": l_tf, "l1_roll": l_ro.mean(), "l1_roll_last": l_ro[-1]}
        if pred.latent == "laplace":
            out["aux"] = pred.scale.loss(h, p_tf, y[:, 1:], w[:, 1:])
        if hy:
            out["vae_tf"] = vae_l1(pv_tf, zvt[:, 1:], fv[:, 1:])
            out["vae_roll"] = torch.stack(lv_ro).mean()
    out["loss"] = l_tf + out["l1_roll"] + lam * out.get("aux", 0.0)
    if hy:
        out["loss"] = out["loss"] + vae_weight * (out["vae_tf"] + out["vae_roll"])
    if lf:
        out["flow"] = torch.stack(lf).mean()
        out["loss"] = out["loss"] + flow_weight * out["flow"]
    return out


@torch.no_grad()
def ablations(pred) -> dict:
    """Inputs switched off one at a time at evaluation (each one is also dropped at random in training):
    weather action / Tessera land context (meteo_tessera), DEM / date (p_drop_static > 0)."""
    abl = {}
    if pred.cond == "meteo_tessera":
        abl["no_weather"] = {"use_cond": False, "use_tessera": True}
        abl["no_tessera"] = {"use_cond": True, "use_tessera": False}
    if pred.p_static:
        abl["no_dem"] = {"use_dem": False}
        abl["no_date"] = {"use_date": False}
    if getattr(pred, "anchor", ""):
        abl["no_anchor"] = {"use_anchor": False}
    return abl


def evaluate(pred, enc, dl, cfg, dev):
    pred.eval()
    n_fut = N_STEPS - N_CTX
    hy = bool(pred.vae_dim)                    # hybrid: EO-VAE token forecast (what gets decoded to pixels)
    abl = ablations(pred)
    agg = defaultdict(float)
    per_step = torch.zeros(n_fut)
    n = 0
    for i, b in enumerate(dl):
        if cfg["run"].get("val_batches") and i >= cfg["run"]["val_batches"]:
            break
        b = to_device(b, dev)
        z, tv = encode_steps(enc, b, cfg["loss"]["token_valid_frac"], cfg["model"].get("frame_agg", "mean"))
        B = z.size(0)
        w, yf = tv[:, N_CTX:].float(), z[:, N_CTX:]
        kv = {}
        if hy:
            zin, zvt, fv = vae_targets(b, cfg["loss"]["token_valid_frac"])
            kv = {"zv_ctx": zin[:, :N_CTX]}
            last = zvt[:, N_CTX - 1, :, 1:].expand(-1, -1, 2, -1)                          # last context frame
            agg["val_vae_persist"] += vae_l1(last[:, None].expand(-1, n_fut, -1, -1, -1).flatten(-2),
                                             zvt[:, N_CTX:], fv[:, N_CTX:]).item() * B
        runs = {"": {}, "_nocond": {"use_cond": False}, **{f"_{k}": a for k, a in abl.items()}}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for suffix, a in runs.items():
                out = pred.rollout(b, z[:, :N_CTX], tv[:, :N_CTX], n_fut, **a, **kv)
                f = (out[0] if hy else out).float()
                agg[f"val_l1{suffix}"] += masked_l1(f, yf, w).item() * B
                if hy:
                    agg[f"val_vae_l1{suffix}"] += vae_l1(out[1], zvt[:, N_CTX:], fv[:, N_CTX:]).item() * B
                if suffix == "":
                    for s_ in range(n_fut):
                        per_step[s_] += masked_l1(f[:, s_], yf[:, s_], w[:, s_]).item() * B
            if hy and pred.flow is not None:   # stochastic futures: one sample, and the median of 4
                smp = torch.stack([pred.rollout(b, z[:, :N_CTX], tv[:, :N_CTX], n_fut, sample=True, **kv)[1].float()
                                   for _ in range(4)])
                agg["val_vae_l1_flow1"] += vae_l1(smp[0], zvt[:, N_CTX:], fv[:, N_CTX:]).item() * B
                agg["val_vae_l1_flowmed4"] += vae_l1(smp.median(0).values, zvt[:, N_CTX:], fv[:, N_CTX:]).item() * B
            p_tf = pred(b, z[:, :-1], tv[:, :-1], zv=zin[:, :-1] if hy else None)[0]
        agg["val_l1_persist"] += masked_l1(z[:, N_CTX - 1:N_CTX].expand_as(yf), yf, w).item() * B
        agg["val_l1_tf"] += masked_l1(p_tf.float()[:, N_CTX - 1:], yf, w).item() * B
        n += B
    pred.train()
    out = {k: v / max(n, 1) for k, v in agg.items()}
    out["val_skill"] = 1 - out["val_l1"] / out["val_l1_persist"]
    if hy:
        out["val_vae_skill"] = 1 - out["val_vae_l1"] / out["val_vae_persist"]
    out["val_l1_by_step"] = [round(x / max(n, 1), 5) for x in per_step.tolist()]
    return out


@torch.no_grad()
def drift(enc_a, enc_b, dl, dev, n_batches: int = 4) -> float:
    """Mean cosine similarity between two encoders' patch tokens on the first validation batches."""
    sims = []
    for i, b in enumerate(dl):
        if i >= n_batches:
            break
        v = b["video"][:, :2].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            sims.append(F.cosine_similarity(enc_a(v).float(), enc_b(v).float(), dim=-1).mean().item())
    return sum(sims) / max(len(sims), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage2_ac_weather.yaml")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    seed_all(cfg["run"]["seed"])
    run = Path(cfg["run"]["dir"]); run.mkdir(parents=True, exist_ok=True)
    log = Logger(run)
    dev = torch.device("cuda")
    start = time.time()

    m = cfg["model"]
    enc, pred_sd, vcfg = load_stage1(m["stage1_ckpt"])       # predictor blocks (and V-JEPA encoder) from stage 1
    if m.get("pred_init", "stage1") == "random":              # ablation: same architecture, no V-JEPA 2 / stage-1 weights
        pred_sd = None
    if m.get("encoder", "vjepa") == "dofa":                   # frozen EO encoder instead; predictor keeps its blocks
        del enc
        enc = DOFAEncoder(m.get("dofa_ckpt", DOFA_CKPT), layers=m.get("layers"))
        vcfg = VJEPA2Config.from_dict({**vcfg.to_dict(), "hidden_size": enc.dim})
        vcfg._attn_implementation = "sdpa"
    enc.to(dev).eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    ft = m.get("enc_finetune_blocks", 0)
    enc_ema = enc_orig = None
    if ft:                                     # online encoder (last ft blocks trainable) + EMA target encoder
        assert m.get("encoder") == "dofa", "encoder fine-tuning is implemented for the DOFA encoder"
        enc.set_trainable(ft)
        enc_ema = copy.deepcopy(enc).eval()
        enc_orig = copy.deepcopy(enc).eval()   # original DOFA, only for drift monitoring
        for e in (enc_ema, enc_orig):
            for p in e.parameters():
                p.requires_grad_(False)
    pred = ACPredictor(vcfg, pred_sd, cond=m["cond"], n_steps=N_STEPS, p_drop=m["p_drop"], latent=m["latent"],
                       meso_vars=m.get("meso_vars", 5), meso_hist_days=m.get("meso_hist_days", 0),
                       grad_ckpt=m["grad_ckpt"], vae_dim=m.get("vae_dim", 0), use_location=m.get("use_location", True),
                       p_drop_static=m.get("p_drop_static", 0.0), vae_flow=m.get("vae_flow", False),
                       anchor=m.get("anchor", ""), p_drop_anchor=m.get("p_drop_anchor", 0.15)).to(dev)
    if pred_sd is None:                                       # V-JEPA's from-scratch init for the transformer blocks
        for mod in [*pred.layers.modules(), pred.in_proj, pred.norm, pred.out_proj]:
            if isinstance(mod, torch.nn.Linear):
                torch.nn.init.trunc_normal_(mod.weight, std=0.02)
                if mod.bias is not None:
                    torch.nn.init.zeros_(mod.bias)
            elif isinstance(mod, torch.nn.LayerNorm):
                torch.nn.init.ones_(mod.weight); torch.nn.init.zeros_(mod.bias)

    o = cfg["optim"]
    new_mods = ["cld", "dem.", "type_emb", "f1.", "f2.", "tes.", "null", "scale.", "in_vae.", "out_vae.", "flow.", "anc_"]   # "null" covers null_state
    if m.get("encoder", "vjepa") != "vjepa":
        new_mods += ["in_proj.", "out_proj."]                 # re-initialised for the new encoder width
    new = {k: o["new_lr_scale"] for k in new_mods}
    groups = param_groups(pred.named_parameters(), o["wd"], new)
    if ft:
        groups += param_groups((("enc." + k, p) for k, p in enc.named_parameters()), o["wd"],
                               {"enc.": o.get("enc_lr_scale", 0.1)})
    opt = torch.optim.AdamW(groups, lr=o["lr"], betas=(0.9, 0.999))
    step, best = 0, float("inf")
    ck = run / "last.pt"
    if ck.exists():
        s = torch.load(ck, map_location="cpu")
        pred.load_state_dict(s["pred"]); opt.load_state_dict(s["opt"]); step = s["step"]; best = s.get("best", best)
        if ft:
            enc.load_state_dict(s["enc"]); enc_ema.load_state_dict(s["enc_ema"])
        log.log(event="resume", step=step)
    else:
        if m.get("init_ckpt"):                 # warm start (e.g. adding the flow head to a trained hybrid)
            miss, unexp = pred.load_state_dict(torch.load(m["init_ckpt"], map_location="cpu")["pred"], strict=False)
            log.log(event="init", ckpt=m["init_ckpt"], missing=len(miss), unexpected=len(unexp),
                    missing_prefixes=sorted({k.split(".")[0] for k in miss}))
        log.log(event="start", enc_params_frozen=count_params(enc), pred_params=count_params(pred), cfg=cfg)

    dl_tr, dl_val = make_loaders(cfg)
    log.log(event="data", n_train=len(dl_tr.dataset), n_val=len(dl_val.dataset))
    r, total, lam = cfg["run"], o["total_steps"], cfg["loss"].get("latent_weight", 0.0)
    stop = False
    while step < total and not stop:
        for b in dl_tr:
            b = to_device(b, dev)
            lr = cosine_lr(step, total, o["warmup"], o["lr"], o["final_lr"])
            set_lr(opt, lr)
            fa, tvf, npass = m.get("frame_agg", "mean"), cfg["loss"]["token_valid_frac"], rollout_passes(cfg, step, total)
            vae = vae_targets(b, tvf) if m.get("vae_dim") else None
            vw = cfg["loss"].get("vae_weight", 1.0)
            fkw = {"flow_weight": cfg["loss"].get("flow_weight", 1.0), "flow_rows": cfg["loss"].get("flow_rows", 64)}
            if ft:
                z, tv = encode_steps_grad(enc, b, tvf, fa)
                z_tgt, _ = encode_steps(enc_ema, b, tvf, fa)
                out = step_loss(pred, z, tv, b, lam, z_tgt, npass, vae, vw, **fkw)
            else:
                z, tv = encode_steps(enc, b, tvf, fa)
                out = step_loss(pred, z, tv, b, lam, passes=npass, vae=vae, vae_weight=vw, **fkw)
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            params = [p for g in opt.param_groups for p in g["params"]]
            gn = torch.nn.utils.clip_grad_norm_(params, o["clip"])
            opt.step()
            step += 1
            if ft:                             # EMA target update; momentum ramps ema_start -> 1 (V-JEPA)
                mom = m["ema_start"] + (1.0 - m["ema_start"]) * min(1.0, step / total)
                with torch.no_grad():
                    for pe, po in zip(enc_ema.parameters(), enc.parameters()):
                        pe.mul_(mom).add_(po.detach(), alpha=1 - mom)
            if step % r["log_every"] == 0 or step == 1:
                log.log(step=step, **{k: v.item() for k, v in out.items()}, passes=npass, lr=lr, grad_norm=gn.item(),
                        valid_frac=tv.float().mean().item(), mem_gb=torch.cuda.max_memory_allocated() / 1e9)
            last = step >= total or not time_left_ok(start, r["budget_h"])
            if step % r["val_every"] == 0 or last:
                v = evaluate(pred, enc_ema if ft else enc, dl_val, cfg, dev)
                if ft:
                    v["enc_drift_cos"] = drift(enc_ema, enc_orig, dl_val, dev)
                sel = v[cfg["run"].get("select", "val_vae_l1" if m.get("vae_dim") else "val_l1")]
                is_best = sel < best
                best = min(best, sel)
                log.log(step=step, best_val=best, **v)
                state = dict(pred=pred.state_dict(), opt=opt.state_dict(), step=step, best=best, cfg=cfg,
                             vjepa_cfg=vcfg.to_dict())
                if ft:
                    state.update(enc=enc.state_dict(), enc_ema=enc_ema.state_dict())
                save_ckpt(ck, **state)
                if is_best:
                    save_ckpt(run / "best.pt", **{k: v_ for k, v_ in state.items() if k != "opt"})
            if last:
                stop = True
                break
    log.log(event="end", step=step, best_val=best, done=step >= total)


if __name__ == "__main__":
    main()
