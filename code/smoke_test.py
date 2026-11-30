"""Smoke test on a tiny batch: surgery equivalence, shapes, masking, param counts, loss decreases (both
stages), anomaly-CFG + flow sampling, and per-step throughput at the production batch size."""
from __future__ import annotations

import copy
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import VJEPA2Model

from data.cubes import list_cubes
from data.earthnet2021 import EarthNet2021
from models.encoder import VJEPA2_PATH, load_pretrained
from models.masking import GENERATORS, multiblock_masks, token_valid
from models.predictor import EOPredictor, JEPAPredictor
from train_stage1 import jepa_loss
from train_stage2 import step_loss
from train_utils import count_params, to_device

STATS = "/nfs-stor/diaa.abuhani/eojepa/stats_smoke"
dev = torch.device("cuda")
torch.manual_seed(0)
cfg = {"loss": {"token_valid_frac": 0.5}}


def check(name, ok):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}", flush=True)
    if not ok:
        sys.exit(1)


def overfit(params, loss_fn, steps=40, lr=1e-4):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    ls = []
    for i in range(steps):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l = loss_fn()
        opt.zero_grad(); l.backward(); opt.step()
        ls.append(l.item())
    return ls


def timed(fn, n=5):
    fn(); torch.cuda.synchronize(); t = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / n


def main():
    # ---- 1. patch-embedding surgery: conv8(x) == conv16(upsample2x(x)) on RGB, NIR = 0
    base = VJEPA2Model.from_pretrained(VJEPA2_PATH).to(dev).eval()
    enc, pred_sd, vcfg = load_pretrained(VJEPA2_PATH, patch=8, grad_ckpt=True)
    enc.to(dev)
    x = torch.randn(1, 2, 3, 8, 8, device=dev)  # one 8x8 patch: exact identity holds per patch
    with torch.no_grad():
        e16 = base.encoder.embeddings(F.interpolate(x[0], scale_factor=2, mode="bilinear",
                                                    align_corners=False)[None])
        e8 = enc.enc.embeddings(torch.cat([x, torch.zeros_like(x[:, :, :1])], 2))
    rel = ((e8 - e16).norm() / e16.norm()).item()
    print(f"patch surgery rel. error vs 2x-upsampled pretrained: {rel:.2e}")
    check("patch 16->8 resize reproduces pretrained response", rel < 1e-3)
    del base

    # ---- 2. data
    paths = list_cubes("train")[:300]
    ds = EarthNet2021(paths[:16], f"{STATS}/stats.npz", f"{STATS}/weather_train.npz")
    b = to_device(next(iter(DataLoader(ds, batch_size=2, shuffle=False))), dev)
    for k, v in b.items():
        print(f"  batch[{k}]: {tuple(v.shape)} {v.dtype}")
    check("video (B,30,4,128,128)", tuple(b["video"].shape) == (2, 30, 4, 128, 128))
    tv = token_valid(b["valid"])
    print(f"  pixel valid frac {b['valid'].float().mean():.3f}, token valid frac {tv.float().mean():.3f}")
    check("token grid 15*16*16 = 3840", tv.shape[1] == 3840)

    # ---- 3. masking
    for g in GENERATORS:
        ci, ti = multiblock_masks(4, **g)
        inter = any(len(set(ci[j].tolist()) & set(ti[j].tolist())) for j in range(4))
        print(f"  generator {g}: ctx {tuple(ci.shape)}, tgt {tuple(ti.shape)}, masked frac {ti.shape[1]/3840:.2f}")
        check("context and target disjoint, in range", not inter and ci.max() < 3840 and ti.max() < 3840)

    # ---- 4. stage 1 shapes, params, overfit
    pred1 = JEPAPredictor(vcfg, pred_sd, grad_ckpt=True).to(dev)
    tgt_enc = copy.deepcopy(enc).eval().requires_grad_(False)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        full = enc(b["video"])
    print(f"  encoder out {tuple(full.shape)}; enc params {count_params(enc)/1e6:.1f}M, "
          f"stage-1 predictor {count_params(pred1)/1e6:.1f}M")
    check("encoder tokens (B,3840,1024)", tuple(full.shape) == (2, 3840, 1024))
    ls = overfit(list(enc.parameters()) + list(pred1.parameters()),
                 lambda: jepa_loss(enc, tgt_enc, pred1, b, cfg)[0], steps=40, lr=5e-5)
    print(f"  stage-1 loss: first {ls[0]:.4f} -> last5 mean {sum(ls[-5:])/5:.4f}")
    check("stage-1 loss decreases", sum(ls[-5:]) / 5 < ls[0])

    # ---- 5. stage 2 (EMA encoder frozen, predictor from stage-1 predictor)
    enc2 = tgt_enc
    pred2 = EOPredictor(vcfg, pred1.p.state_dict(), latent="flow", grad_ckpt=True).to(dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ctx = enc2(b["video"][:, :10])
        c_clim, c_sp = pred2.cond(b, ctx, token_valid(b["valid"])[:, :1280])
    print(f"  ctx {tuple(ctx.shape)}, c_clim {tuple(c_clim.shape)}, c_spatial {tuple(c_sp.shape)}, "
          f"inject before blocks {pred2.inject_at}")
    print(f"  stage-2 predictor {count_params(pred2)/1e6:.2f}M (conditioning {count_params(pred2.cond)/1e6:.2f}M, "
          f"flow head {count_params(pred2.flow)/1e6:.2f}M)")
    check("ctx tokens (B,1280,1024)", tuple(ctx.shape) == (2, 1280, 1024))

    def l2():
        out, _ = step_loss(pred2, enc2, b, cfg)
        return out["l1"] + 0.5 * out["aux"]
    ls = overfit(pred2.parameters(), l2, steps=40, lr=3e-4)
    print(f"  stage-2 loss: first {ls[0]:.4f} -> last5 mean {sum(ls[-5:])/5:.4f}; |gate| {pred2.gates.abs().mean():.2e}")
    check("stage-2 loss decreases", sum(ls[-5:]) / 5 < ls[0])
    check("gates moved off zero", pred2.gates.abs().sum().item() > 0)

    pred2.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        tvc = token_valid(b["valid"])[:, :1280]
        pc = pred2.forecast(b, ctx, tvc, cfg_scale=1.0)
        pg = pred2.forecast(b, ctx, tvc, cfg_scale=2.0)
        s1 = pred2.forecast(b, ctx, tvc, sample=True)
        s2 = pred2.forecast(b, ctx, tvc, sample=True)
    print(f"  forecast {tuple(pc.shape)}; |CFG2 - cond| {(pg - pc).abs().mean():.3e}; "
          f"|sample1 - sample2| {(s1 - s2).abs().mean():.3e}")
    check("forecast (B,2560,1024)", tuple(pc.shape) == (2, 2560, 1024))
    check("flow samples are stochastic", (s1 - s2).abs().mean() > 0)
    # anomaly dropout removes c_anom only: uncond - cond must equal -anom(anom) exactly
    with torch.no_grad():
        cc, sc = pred2.cond(b, ctx.float(), tvc, use_anomaly=True)
        cu, su = pred2.cond(b, ctx.float(), tvc, use_anomaly=False)
        from models.weather import tubelet_mean
        diff = (sc - su)[:, :, 0] - pred2.cond.anom(tubelet_mean(b["anom"]))
    check("anomaly drop removes only c_anom (clim, stress, rest kept)",
          diff.abs().max().item() < 1e-4 and torch.equal(cc, cu))
    pred2.train()

    # Laplace NLL head
    pred3 = EOPredictor(vcfg, pred1.p.state_dict(), latent="laplace", grad_ckpt=True).to(dev)

    def l3():
        out, _ = step_loss(pred3, enc2, b, cfg)
        return out["l1"] + 0.5 * out["aux"]
    ls = overfit(pred3.parameters(), l3, steps=40, lr=3e-4)
    print(f"  laplace: loss first {ls[0]:.4f} -> last5 mean {sum(ls[-5:])/5:.4f}; head {count_params(pred3.scale)/1e6:.2f}M")
    check("laplace loss decreases", sum(ls[-5:]) / 5 < ls[0])
    pred3.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        a1, a2 = pred3.forecast(b, ctx, tvc, sample=True), pred3.forecast(b, ctx, tvc, sample=True)
    check("laplace samples are stochastic", (a1 - a2).abs().mean() > 0)
    del pred3

    # ---- 6. throughput at production batch size 8
    ds8 = EarthNet2021(paths[:16], f"{STATS}/stats.npz", f"{STATS}/weather_train.npz")
    b8 = to_device(next(iter(DataLoader(ds8, batch_size=8))), dev)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred1.parameters()), lr=1e-8)

    def s1step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l, _ = jepa_loss(enc, tgt_enc, pred1, b8, cfg)
        opt.zero_grad(); l.backward(); opt.step()
    torch.cuda.reset_peak_memory_stats()
    t1 = timed(s1step)
    m1 = torch.cuda.max_memory_allocated() / 1e9
    del opt
    opt2 = torch.optim.AdamW(pred2.parameters(), lr=1e-8)

    def s2step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out, _ = step_loss(pred2, enc2, b8, cfg)
            l = out["l1"] + 0.5 * out["aux"]
        opt2.zero_grad(); l.backward(); opt2.step()
    torch.cuda.reset_peak_memory_stats()
    t2 = timed(s2step)
    m2 = torch.cuda.max_memory_allocated() / 1e9
    print(f"  B=8 stage-1 {t1:.2f}s/step ({m1:.1f} GB), stage-2 {t2:.2f}s/step ({m2:.1f} GB) "
          f"on {torch.cuda.get_device_name()}")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
