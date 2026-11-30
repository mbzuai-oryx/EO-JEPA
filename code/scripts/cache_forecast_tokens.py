"""Cache the hybrid world model's forecast EO-VAE tokens for the EarthNet2021 training cubes (GPU job), as inputs for
the decoder-alignment diagnostic (train_decoder_align.py).

For every cube of the train / held-out split: 10-step deterministic rollout (w = 1) from the 5 context steps, exactly
as at test time; the predicted EO-VAE tokens (10 steps x 256 cells x 2 frames x 128) are stored in float16.
Output: forecast_tokens/<tag>/<split>.npy (N, 10, 256, 256) and <split>_names.npy (cube file stems).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.cubes import train_val_split  # noqa: E402
from data.earthnet2021 import EarthNet2021  # noqa: E402
from models.world_model import N_CTX_STEPS, N_STEPS, WorldModel  # noqa: E402
from train_stage2_ac import vae_targets  # noqa: E402
from train_utils import to_device  # noqa: E402

OUT = Path("/nfs-stor/diaa.abuhani/eojepa/forecast_tokens")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/nfs-stor/diaa.abuhani/eojepa/runs/stage2_ac_hybrid_frozen/best.pt")
    ap.add_argument("--tag", default="hybrid_frozen")
    ap.add_argument("--splits", nargs="+", default=["val", "train"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    dev = torch.device("cuda")
    wm = WorldModel.load(a.ckpt, dev)
    d, flags = wm.cfg["data"], wm.data_flags()
    tr, val = train_val_split(d["root"], d.get("val_frac", 0.02))
    (OUT / a.tag).mkdir(parents=True, exist_ok=True)
    for split in a.splits:
        paths = (tr if split == "train" else val)[: a.limit or None]
        ds = EarthNet2021(paths, d["stats"], d["weather"], flags["tessera"], flags["meso"], flags["era5land"],
                          vae_latents=d["vae_latents"])
        arr = np.lib.format.open_memmap(OUT / a.tag / f"{split}.npy", mode="w+", dtype=np.float16,
                                        shape=(len(paths), N_STEPS - N_CTX_STEPS, 256, 2 * wm.pred.vae_dim))
        dl = DataLoader(Subset(ds, range(len(paths))), batch_size=a.batch_size, num_workers=a.workers)
        t0, off = time.time(), 0
        with torch.no_grad():
            for k, b in enumerate(dl):
                b = to_device(b, dev)
                z, tv = wm._steps(b)
                zin = vae_targets(b, wm.tvf)[0]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, vc = wm.pred.rollout(b, z[:, :N_CTX_STEPS], tv[:, :N_CTX_STEPS], N_STEPS - N_CTX_STEPS,
                                            zv_ctx=zin[:, :N_CTX_STEPS])
                n = vc.size(0)
                arr[off:off + n] = vc.float().cpu().numpy().astype(np.float16)
                off += n
                if k % 100 == 0:
                    print(f"{split} {off}/{len(paths)} {(time.time() - t0) / 60:.1f} min", flush=True)
        arr.flush()
        np.save(OUT / a.tag / f"{split}_names.npy", np.array([Path(p).stem for p in paths]))
        print(f"{split}: {arr.shape} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
