"""Official EarthNet2021 long-horizon tracks with the hybrid world model (chunked autoregressive rollout).

Tracks (eval/windows.LONG): extreme_test_split (20 context -> 40 target frames, 200 days) and seasonal_test_split
(70 context -> 140 target frames, 700 days). The world model was trained on 150-day windows (5 context + 10
forecast steps of 2 frames), so the forecast is a chain of standard windows: chunk 0 starts 10 frames before the
end of the official context and uses those 10 true frames; chunk k > 0 uses the last 5 steps predicted by chunk
k - 1 (DOFA latent and EO-VAE tokens) as its context. Weather (ERA5-Land, 90 antecedent days), date and DEM
follow each chunk's own window; Tessera is the year before the first context frame for every chunk. The model
sees only the last 10 context frames; the persistence baseline uses the full official context.

Writes toolkit-format predictions (B, G, R, NIR reflectance, (128, 128, 4, T) float16) for
  forecast     full model (weather on)
  no_weather   weather action switched off (land context kept), to measure what weather adds at long range
  persistence  last cloud-free pixel of the full official context
to preds/<name>/<split>/<method>/<tile>/<cube>.npz; score with scripts/score_ens.py --split <split>.
"""
from __future__ import annotations

import argparse
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from data.cubes import cube_name
from data.earthnet2021 import BAND_ORDER
from data.weather import to_physical
from eval.windows import CHUNK, LONG, load_windows
from eval_eowm import SeasonalWindows
from eval_hybrid import Decoder, WEATHER_OFF
from models.world_model import N_CTX_STEPS, WorldModel
from train_eovae import WL, to_vae
from train_stage2_ac import vae_targets
from train_utils import to_device

ROOT = Path("/nfs-stor/diaa.abuhani/eojepa")
METHODS = {"forecast": {}, "no_weather": WEATHER_OFF}
# operating modes (one trained model; Tessera was dropped at random in training): forecast mode = Tessera on (the
# defaults above); response mode = Tessera land prior off, so the rollout follows the weather (paper Sec. modes)
RESPONSE = {"use_tessera": False}
RESPONSE_FADE = {"use_cond": False, "use_tessera": False}
CUBE_KEYS = ("raw0", "persist", "cube_idx")          # per cube; every other batch key is per chunk (B, K, ...)


class CubeChunks(Dataset):
    """One item per cube: all its chunk windows built from the files opened once, stacked on dim 0 (K chunks),
    plus raw0 (10, 4, H, W): chunk 0's true context reflectance (R, G, B, NIR, NaN -> 0, clipped) for the EO-VAE
    encoder, and persist (4, H, W): last cloud-free pixel of the FULL official context (B, G, R, NIR)."""

    def __init__(self, wins, n_ctx, stats, meso, era5land, bench, tessera):
        self.sw = SeasonalWindows(wins, stats, meso, era5land, bench, tessera)
        self.n_ctx = n_ctx
        groups = OrderedDict()
        for i, w in enumerate(wins):
            groups.setdefault(w["cube"], []).append(i)
        self.cubes = list(groups.items())

    def __len__(self):
        return len(self.cubes)

    def __getitem__(self, c):
        cube, idx = self.cubes[c]
        w0 = self.sw.w[idx[0]]
        zc, zt = dict(np.load(w0["ctx"])), dict(np.load(w0["tgt"]))
        phys = to_physical(zc["mesodynamic"])
        items = [self.sw.build(i, zc, zt, phys) for i in idx]
        out = {k: torch.stack([it[k] for it in items]) for k in items[0] if torch.is_tensor(items[0][k])}
        hc = zc["highresdynamic"].astype(np.float32)                                      # (H, W, 5, n_ctx)
        s0 = w0["start"]
        out["raw0"] = torch.from_numpy(np.ascontiguousarray(np.clip(np.nan_to_num(
            hc[:, :, BAND_ORDER, s0:s0 + 10]), 0, 1).transpose(3, 2, 0, 1)))
        ok = ~((hc[:, :, 4] >= 0.5) | np.isnan(hc[:, :, :4]).any(2))                       # (H, W, T)
        t = np.where(ok, np.arange(hc.shape[-1])[None, None], -1).max(-1)                 # last valid frame
        last = np.take_along_axis(np.nan_to_num(hc[:, :, :4]), np.maximum(t, 0)[:, :, None, None], -1)[..., 0]
        out["persist"] = torch.from_numpy(np.clip(np.where((t >= 0)[..., None], last, 0), 0, 1).transpose(2, 0, 1).copy())
        out["cube_idx"] = torch.tensor(c)
        return out


@torch.no_grad()
def encode_vae(dec, raw):
    """raw (B, 10, 4, H, W) -> EO-VAE tokens (B, 30, 256, 128): the 10 context frames, zeros after (unused)."""
    B = raw.size(0)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = dec.m.encode_to_latent(to_vae(raw.flatten(0, 1)), dec.wvs)                     # (B*10, 128, 16, 16)
    z = z.float().flatten(2).transpose(1, 2).reshape(B, 10, 256, -1)
    return torch.cat([z, torch.zeros(B, 20, 256, z.size(-1), device=z.device)], 1)


def guide_kw(w: float) -> dict:
    """Weather guidance for one chunk: w = 1 full model, w = 0 weather off (one pass), else u + w (c - u)."""
    if w == 1.0:
        return {}
    return dict(WEATHER_OFF) if w == 0.0 else {"cfg_scale": w, "uncond": WEATHER_OFF}


@torch.no_grad()
def forecast(wm, dec, b, n_chunks, kw, later: dict[str, dict] | None = None, enc=None):
    """Chunked rollout -> reflectance (B, 20 * n_chunks, 4, H, W), R, G, B, NIR, with kw in every chunk.
    later = {name: kw_k}: also return, per name, the forecast that shares chunk 0 (run with kw) and uses kw_k in
    chunks 1 .. n_chunks - 1 (e.g. weather guidance after the first chunk); kw_k may be a function of the chunk
    index k (e.g. decaying guidance). Returns a dict name -> frames, where "" is the plain forecast."""
    chunk = lambda k: {kk: v[:, k] for kk, v in b.items() if kk not in CUBE_KEYS}
    b0 = chunk(0)
    b0["vae"] = encode_vae(enc or dec, b["raw0"])                   # enc: EO-VAE whose encoder the model was trained on
    z, tv = wm._steps(b0)
    zin, _, _ = vae_targets(b0, wm.tvf)
    B = z.size(0)

    def run(k, zc, vc, zvc, kwk):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pz, pv = wm.pred.rollout(chunk(k), zc, vc, CHUNK // 2, zv_ctx=zvc, **kwk)
        C = pv.size(-1) // 2
        tok = pv.float().view(B, -1, 256, 2, C).permute(0, 1, 3, 2, 4).reshape(-1, 256, C)
        return dec(tok).view(B, CHUNK, 4, 128, 128), pz[:, -N_CTX_STEPS:], pv[:, -N_CTX_STEPS:]

    f0, zc0, zvc0 = run(0, z[:, :N_CTX_STEPS], tv[:, :N_CTX_STEPS], zin[:, :N_CTX_STEPS], kw)
    ones = torch.ones_like(tv[:, :N_CTX_STEPS])
    out = {}
    for name, kwk in {"": kw, **(later or {})}.items():
        frames, zc, zvc = [f0], zc0, zvc0
        for k in range(1, n_chunks):
            f, zc, zvc = run(k, zc, ones, zvc, kwk(k) if callable(kwk) else kwk)
            frames.append(f)
        out[name] = torch.cat(frames, 1)
    return out


def save(arr, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, highresdynamic=arr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "runs/stage2_ac_hybrid_frozen/best.pt"))
    ap.add_argument("--vae_ckpt", default=str(ROOT / "runs/eovae_ft/best.pt"), help="decoder (e.g. runs/decoder_align)")
    ap.add_argument("--enc_vae_ckpt", default="", help="EO-VAE for encoding the context (default: --vae_ckpt); "
                    "the world model was trained on runs/eovae_ft tokens")
    ap.add_argument("--bench", choices=list(LONG), default="extreme_long")
    ap.add_argument("--name", default="hybrid_frozen_long")
    ap.add_argument("--methods", nargs="*", default=list(METHODS))
    ap.add_argument("--guide", nargs="*", type=float, default=[],
                    help="weather guidance weights for chunks >= 1 (chunk 0 = full model): writes guide<w> methods")
    ap.add_argument("--decay", nargs="*", type=float, default=[],
                    help="weather decay: guidance weight gamma**k in chunk k >= 1 (chunk 0 = full model): writes decay<gamma>")
    ap.add_argument("--response", action="store_true",
                    help="response mode (Tessera off): writes response (weather in every chunk) and response_fade "
                         "(weather in chunk 0 only), sharing chunk 0")
    ap.add_argument("--no_persistence", action="store_true", help="skip rewriting the persistence predictions")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="debug: first n cubes of the shard")
    ap.add_argument("--batch_cubes", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    dev = torch.device("cuda")
    split, n_ctx, n_tgt = LONG[a.bench]
    n_chunks = n_tgt // CHUNK

    wm = WorldModel.load(a.ckpt, dev)
    dec = Decoder(a.vae_ckpt, dev)
    enc = Decoder(a.enc_vae_ckpt, dev) if a.enc_vae_ckpt else None
    flags = wm.data_flags()
    wins = load_windows(a.bench)
    ds = CubeChunks(wins, n_ctx, wm.cfg["data"]["stats"], flags["meso"], flags["era5land"], a.bench,
                    wm.tessera_path(f"{a.bench}_windows"))
    sel = list(range(a.shard, len(ds), a.n_shards))[: a.limit or None]
    dl = DataLoader(torch.utils.data.Subset(ds, sel), batch_size=a.batch_cubes, num_workers=a.workers)
    out = ROOT / "preds" / a.name / split
    print(f"{a.bench}: {len(ds)} cubes x {n_chunks} chunks, shard {a.shard}/{a.n_shards} = {len(sel)} cubes, "
          f"{wm.kind} step {wm.step} -> {out}", flush=True)
    t0, n = time.time(), 0
    for b in dl:
        b = to_device(b, dev)
        res = {m: forecast(wm, dec, b, n_chunks, METHODS[m], enc=enc)[""] for m in a.methods}
        later = {f"guide{w:.2f}": guide_kw(w) for w in a.guide}
        later.update({f"decay{g:.2f}": (lambda k, g=g: guide_kw(g ** k)) for g in a.decay})
        if later:
            gres = forecast(wm, dec, b, n_chunks, {}, later, enc=enc)
            res.update({k: v for k, v in gres.items() if k})
        if a.response:
            rres = forecast(wm, dec, b, n_chunks, RESPONSE, {"response_fade": RESPONSE_FADE}, enc=enc)
            res["response"], res["response_fade"] = rres[""], rres["response_fade"]
        if not a.no_persistence:
            res["persistence"] = b["persist"][:, None].expand(-1, n_tgt, -1, -1, -1)        # already B, G, R, NIR
        for m, x in res.items():
            x = x if m == "persistence" else x[:, :, BAND_ORDER]                            # R,G,B,NIR -> B,G,R,NIR
            x = x.permute(0, 3, 4, 2, 1).cpu().numpy().astype(np.float16)                   # (B, H, W, C, T)
            for j, c in enumerate(b["cube_idx"].tolist()):
                p = ds.sw.w[ds.cubes[c][1][0]]["ctx"]
                save(x[j], out / m / Path(p).parent.name / cube_name(p))
        n += b["cube_idx"].numel()
        if n % 100 < a.batch_cubes:
            el = time.time() - t0
            print(f"  {n}/{len(sel)} cubes, {el/60:.1f} min, eta {el/n*(len(sel)-n)/60:.0f} min", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
