"""EO-VAE latents for GreenEarthNet (phase B2) and the EO-VAE reconstruction check (phase B1, --check).

Each frame (R, G, B, NIR = B04, B03, B02, B8A reflectance; NaN -> 0, clipped to [0, 1]) goes through train_eovae.to_vae
(+1000 DN offset, EO-VAE z-score with the fine-tune's stats, 128 -> 256 px) and the fine-tuned EO-VAE encoder
(runs/eovae_ft/best.pt), giving (128, 16, 16) per frame = one 128-d token per cell of the 16 x 16 grid, exactly as for
EarthNet2021 (scripts/encode_vae_latents.py). B8A is the band EO-VAE's NIR wavelength (0.865 um) was set to.
Outputs under gen/latents/: <split>.npy (N, 30, 256, 128) fp16; <split>_valid.npy (N, 30, 256) uint8 percentage of
clear pixels per token (official mask: dlmask < 1, SCL in {1,2,4,5,6,7}); <split>_meta.json (names relative to the dataset root, start date,
frame days, centre lat / lon).
--check n: encode + decode n validation cubes and report reflectance / NDVI MAE on clear pixels (all, and vegetation
classes of ESA WorldCover: tree 10, shrub 20, grass 30, crop 40), against the EarthNet2021 ceiling.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.greenearthnet import GEN_ROOT, WORK, list_split, read_cube  # noqa: E402
from train_eovae import VAE_DIR, WL, EOFluxVAE, from_vae, ndvi, to_vae  # noqa: E402

SPLITS = ["val_chopped", "ood-t_chopped", "ood-s_chopped", "ood-st_chopped", "iid_chopped", "train"]
VEG = (10, 20, 30, 40)


class Cubes(Dataset):
    def __init__(self, paths, lc=False):
        self.paths, self.lc = paths, lc

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        c = read_cube(self.paths[i])
        x = torch.from_numpy(np.nan_to_num(c["frames"]).clip(0, 1))
        meta = json.dumps({"name": str(Path(self.paths[i]).relative_to(GEN_ROOT)), "start": c["start"].isoformat(),
                           "frame_days": c["frame_days"].tolist(), "lat": c["lat"], "lon": c["lon"]})
        out = (x, torch.from_numpy(c["valid"]), i, meta)
        return out + (torch.from_numpy(c["lc"]),) if self.lc else out


def load_vae(ckpt, dev):
    vae = EOFluxVAE.from_config(f"{VAE_DIR}/model_config.yaml", f"{VAE_DIR}/eo-vae.ckpt", device=dev)
    if ckpt != "base":
        vae.load_state_dict(torch.load(ckpt, map_location="cpu")["vae"])
    return vae.eval()


@torch.no_grad()
def encode(vae, x, wvs):
    B = x.size(0)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = vae.encode_to_latent(to_vae(x.flatten(0, 1)), wvs)                       # (B*30, 128, 16, 16)
    return z.float().flatten(2).transpose(1, 2).reshape(B, 30, 256, 128)


@torch.no_grad()
def check(vae, wvs, dev, n, workers):
    paths = list_split("val_chopped")
    paths = paths[:: max(1, len(paths) // n)][:n]
    dl = DataLoader(Cubes(paths, lc=True), batch_size=2, num_workers=workers)
    acc = {k: [0.0, 0] for k in ("refl", "ndvi", "ndvi_veg")}
    t0 = time.time()
    for x, v, _, _, lc in dl:
        x, v, lc = x.to(dev), v.to(dev), lc.to(dev)
        z = encode(vae, x, wvs)
        B = x.size(0)
        zz = z.reshape(B * 30, 16, 16, 128).permute(0, 3, 1, 2)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = vae.decode(zz, wvs)
        y = from_vae(y).clamp(0, 1).view(B, 30, 4, 128, 128)
        m = v.float()
        veg = m * torch.isin(lc, torch.tensor(VEG, device=dev))[:, None].float()
        e = (y - x).abs().mean(2)
        nd = (ndvi(y.flatten(0, 1)) - ndvi(x.flatten(0, 1))).abs().view(B, 30, 128, 128)
        for k, (err, w) in {"refl": (e, m), "ndvi": (nd, m), "ndvi_veg": (nd, veg)}.items():
            acc[k][0] += float((err * w).sum()); acc[k][1] += float(w.sum())
    r = {k: s / max(c, 1) for k, (s, c) in acc.items()}
    print(json.dumps({"check_cubes": len(paths), **r, "minutes": (time.time() - t0) / 60}), flush=True)
    (WORK / "latents").mkdir(parents=True, exist_ok=True)
    (WORK / "latents" / "eovae_check.json").write_text(json.dumps({"cubes": len(paths), **r}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/nfs-stor/diaa.abuhani/eojepa/runs/eovae_ft/best.pt")
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--check", type=int, default=0, help="B1: reconstruction check on n validation cubes, then exit")
    a = ap.parse_args()
    dev = torch.device("cuda")
    vae = load_vae(a.ckpt, dev)
    wvs = torch.tensor(WL, device=dev)
    if a.check:
        check(vae, wvs, dev, a.check, a.workers)
        return
    out = WORK / "latents"
    out.mkdir(parents=True, exist_ok=True)
    for split in a.splits:
        paths = list_split(split)[: a.limit or None]
        if not paths:
            print(f"{split}: no files yet, skipped", flush=True)
            continue
        f = out / f"{split}.npy"
        lat = np.lib.format.open_memmap(f, mode="w+", dtype=np.float16, shape=(len(paths), 30, 256, 128))
        val = np.lib.format.open_memmap(out / f"{split}_valid.npy", mode="w+", dtype=np.uint8, shape=(len(paths), 30, 256))
        meta = [None] * len(paths)
        dl = DataLoader(Cubes(paths), batch_size=4, num_workers=a.workers)
        t0 = time.time()
        for k, (x, v, idx, mt) in enumerate(dl):
            z = encode(vae, x.to(dev), wvs)
            frac = F.avg_pool2d(v.float(), 8).flatten(2)                                     # (B, 30, 256)
            lat[idx.numpy()] = z.cpu().numpy().astype(np.float16)
            val[idx.numpy()] = (frac * 100).round().byte().numpy()
            for i, s in zip(idx.tolist(), mt):
                meta[i] = json.loads(s)
            if k % 500 == 0:
                print(f"{split} {k * 4}/{len(paths)} {(time.time() - t0) / 60:.1f} min", flush=True)
        lat.flush(); val.flush()
        (out / f"{split}_meta.json").write_text(json.dumps({k: [m[k] for m in meta] for k in meta[0]}))
        print(f"{split}: {lat.shape}, clear tokens {float((val[:] >= 50).mean()):.3f}, "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
