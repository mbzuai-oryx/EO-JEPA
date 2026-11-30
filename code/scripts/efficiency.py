"""Parameters, inference FLOPs and latency per EarthNet2021 cube: EO-JEPA-AC hybrid (final pipeline) vs Earthformer.

Ours, per cube (10 context frames -> 20 forecast frames), split by component:
  dofa_ctx      frozen DOFA ViT-B encoding of the 5 context steps (10 frames). wm._steps encodes all 15 steps, so its
                FLOPs / time are scaled by 5 / 15 (per-step encoding is independent).
  eovae_enc_ctx frozen EO-VAE encoder on the 10 context frames (cached on disk in our evaluation; counted here)
  predictor     autoregressive rollout of 10 steps (w = 1: one pass per step, no guidance pass)
  decoder       EO-VAE decoder (aligned) on the 20 forecast frames
Earthformer: CuboidTransformerAuxModel (v1 config) forward on one cube, random weights (FLOPs / latency do not depend on
the weights). FLOPs are torch.utils.flop_counter counts (matmul / conv; 1 multiply-add = 2 FLOPs). Latency: CUDA
synchronised, bf16 autocast for ours (as evaluated), fp32 for Earthformer (as released), batch 1 and 8.
Writes results/experiments/efficiency.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.earthformer_en21 import build_model, model_config, predict as ef_predict  # noqa: E402
from data.cubes import list_cubes  # noqa: E402
from data.earthnet2021 import EarthNet2021Test  # noqa: E402
from eval_hybrid import Decoder  # noqa: E402
from models.world_model import N_CTX_STEPS, N_STEPS, WorldModel  # noqa: E402
from train_eovae import WL, to_vae  # noqa: E402
from train_stage2_ac import vae_targets  # noqa: E402
from train_utils import to_device  # noqa: E402

L = Path("/nfs-stor/diaa.abuhani/eojepa")
dev = torch.device("cuda")
P = lambda m: sum(p.numel() for p in m.parameters())


def flops(fn):
    with FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops()


def latency(fn, reps=10):
    for _ in range(3):
        fn()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / reps


def batch(n):
    wm_cfg = WM.cfg["data"]; flags = WM.data_flags(); split = "iid_test_split"
    paths = list_cubes(split, wm_cfg["root"])[:n]
    ds = EarthNet2021Test(paths, wm_cfg["stats"], str(Path(wm_cfg["stats"]).parent / f"weather_{split}.npz"),
                          WM.tessera_path(split), flags["meso"], flags["era5land"], split, vae_latents=wm_cfg["vae_latents"])
    b = torch.utils.data.default_collate([ds[i] for i in range(n)])
    return to_device(b, dev)


@torch.no_grad()
def ours(n):
    b = batch(n)
    zin, _, _ = vae_targets(b, WM.tvf)
    z, tv = WM._steps(b)
    wvs = torch.tensor(WL, device=dev)
    frames = b["video"][:, :10].float()                                   # stand-in reflectance frames, right shape
    tok = torch.zeros(n * 20, 256, 128, device=dev)                       # 20 frames of packed EO-VAE tokens

    def f_dofa():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            WM._steps(b)

    def f_venc():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            DEC.m.encode_to_latent(to_vae(frames.flatten(0, 1).clamp(0, 1)), wvs)

    def f_pred():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            WM.pred.rollout(b, z[:, :N_CTX_STEPS], tv[:, :N_CTX_STEPS], N_STEPS - N_CTX_STEPS, zv_ctx=zin[:, :N_CTX_STEPS])

    def f_dec():
        DEC(tok)

    r = {}
    for k, fn, scale in [("dofa_ctx", f_dofa, N_CTX_STEPS / N_STEPS), ("eovae_enc_ctx", f_venc, 1.0),
                         ("predictor", f_pred, 1.0), ("decoder", f_dec, 1.0)]:
        r[k] = {"gflops_per_cube": flops(fn) * scale / n / 1e9, "ms_per_cube": latency(fn) * scale / n * 1e3}
    r["total"] = {q: sum(v[q] for v in r.values()) for q in ("gflops_per_cube", "ms_per_cube")}
    return r


@torch.no_grad()
def earthformer(n):
    m = build_model(model_config()).to(dev).eval().requires_grad_(False)   # FlopCounterMode needs no leaf grads under no_grad
    b = {"highresdynamic": torch.rand(n, 30, 128, 128, 5, device=dev), "highresstatic": torch.rand(n, 1, 128, 128, device=dev),
         "mesodynamic": torch.rand(n, 150, 80, 80, 5, device=dev), "mesostatic": torch.rand(n, 1, 80, 80, device=dev)}
    fn = lambda: ef_predict(m, b)
    return P(m), {"gflops_per_cube": flops(fn) / n / 1e9, "ms_per_cube": latency(fn) / n * 1e3}


if __name__ == "__main__":
    WM = WorldModel.load(str(L / "runs/stage2_ac_hybrid_frozen/best.pt"), dev)
    DEC = Decoder(str(L / "runs/decoder_align/best.pt"), dev)
    enc_p = P(WM.enc)
    vae = DEC.m
    venc = P(vae.encoder) if hasattr(vae, "encoder") else None
    vdec = P(vae.decoder) if hasattr(vae, "decoder") else None
    out = {"gpu": torch.cuda.get_device_name(0),
           "params_m": {"dofa_encoder_frozen": enc_p / 1e6, "eovae_encoder_frozen": venc and venc / 1e6,
                        "eovae_decoder_aligned": vdec and vdec / 1e6, "eovae_total": P(vae) / 1e6,
                        "predictor_trained": P(WM.pred) / 1e6}}
    for n in (1, 8):
        out[f"ours_batch{n}"] = ours(n)
        ep, out[f"earthformer_batch{n}"] = earthformer(n)
    out["params_m"]["earthformer_trained"] = ep / 1e6
    print(json.dumps(out, indent=1))
    Path("/home/diaa.abuhani/eojepa/results/experiments/efficiency.json").write_text(json.dumps(out, indent=1))
