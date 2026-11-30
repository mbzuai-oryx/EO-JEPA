"""Precompute EO-VAE latents of every EarthNet2021 frame (GPU job; targets/inputs of the hybrid world model).

Each frame (R,G,B,NIR reflectance, NaN -> 0) goes through train_eovae.to_vae (NIR as B8A, +1000 DN, EO-VAE z-score,
128 -> 256 px) and the (fine-tuned) EO-VAE encoder's posterior mode, packed and BatchNorm-normalised exactly as
EOFluxVAE.encode_to_latent: (128, 16, 16) per frame = one 128-d token per cell of our 16 x 16 grid.
Output under vae_latents/<tag>/: <split>.npy (N, 30, 256, 128) float16 (tokens row-major) + <split>_names.npy.
Splits: train, iid_test_split, ood_test_split (context + target frames), and the EO-WM benchmark windows
(seasonal_windows, extreme_windows; keyed by window uid).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.cubes import list_cubes, target_path  # noqa: E402
from data.earthnet2021 import BAND_ORDER  # noqa: E402
from train_eovae import VAE_DIR, WL, EOFluxVAE, to_vae  # noqa: E402

EN21 = "/nfs-stor/diaa.abuhani/eojepa/data/earthnet2021"
OUT = Path("/nfs-stor/diaa.abuhani/eojepa/vae_latents")


class Cubes(Dataset):
    def __init__(self, items):
        self.items = items                     # (name, ctx path, target path or None, start frame)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        name, p, t, s = self.items[i]
        h = np.load(p)["highresdynamic"][:, :, :4]
        if t is not None:
            h = np.concatenate([h, np.load(t)["highresdynamic"][:, :, :4]], -1)
        h = h[..., s:s + 30]
        x = np.nan_to_num(h[:, :, BAND_ORDER].astype(np.float32)).transpose(3, 2, 0, 1).clip(0, 1)
        return torch.from_numpy(np.ascontiguousarray(x)), i


def items_for(split):
    if split == "train":
        return [(Path(p).stem, p, None, 0) for p in list_cubes("train", EN21)]
    if split.endswith("_windows"):
        from eval.windows import load_windows
        return [(w["uid"], w["ctx"], w["tgt"], w["start"]) for w in load_windows(split.split("_")[0])]
    return [(Path(p).stem, p, target_path(p), 0) for p in list_cubes(split, EN21)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/nfs-stor/diaa.abuhani/eojepa/runs/eovae_ft/best.pt",
                    help="fine-tuned EO-VAE (train_eovae.py); 'base' = released weights")
    ap.add_argument("--tag", default="ft")
    ap.add_argument("--splits", nargs="+",
                    default=["seasonal_windows", "extreme_windows", "iid_test_split", "ood_test_split", "train"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--smoke", type=int, default=0, help="train: only the first n training + 16 validation cubes")
    a = ap.parse_args()
    dev = torch.device("cuda")
    vae = EOFluxVAE.from_config(f"{VAE_DIR}/model_config.yaml", f"{VAE_DIR}/eo-vae.ckpt", device=dev)
    if a.ckpt != "base":
        vae.load_state_dict(torch.load(a.ckpt, map_location="cpu")["vae"])
    vae.eval()
    wvs = torch.tensor(WL, device=dev)
    (OUT / a.tag).mkdir(parents=True, exist_ok=True)
    for split in a.splits:
        items = items_for(split)[: a.limit or None]
        if a.smoke and split == "train":       # the cubes a smoke run of train_stage2_ac.py reads
            from data.cubes import train_val_split
            tr, val = train_val_split(EN21, 0.02)
            keep = {Path(p).stem for p in tr[: a.smoke] + val[:16]}
            items = [it for it in items_for(split) if it[0] in keep]
        f = OUT / a.tag / f"{split}.npy"
        arr = np.lib.format.open_memmap(f, mode="w+", dtype=np.float16, shape=(len(items), 30, 256, 128))
        dl = DataLoader(Cubes(items), batch_size=4, num_workers=a.workers)
        t0 = time.time()
        with torch.no_grad():
            for k, (x, idx) in enumerate(dl):
                B = x.size(0)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z = vae.encode_to_latent(to_vae(x.to(dev).flatten(0, 1)), wvs)          # (B*30, 128, 16, 16)
                z = z.float().flatten(2).transpose(1, 2).reshape(B, 30, 256, 128)
                arr[idx.numpy()] = z.cpu().numpy().astype(np.float16)
                if k % 500 == 0:
                    print(f"{split} {k * 4}/{len(items)} {(time.time() - t0) / 60:.1f} min", flush=True)
        arr.flush()
        np.save(OUT / a.tag / f"{split}_names.npy", np.array([it[0] for it in items]))
        print(f"{split}: {arr.shape} -> {f}, {(time.time() - t0) / 60:.1f} min, |z| mean {np.abs(arr[:64]).mean():.3f}",
              flush=True)


if __name__ == "__main__":
    main()
