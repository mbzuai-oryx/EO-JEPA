"""Forecast latents of the v2 world model for the Contextformer-decoder experiment (2026-10-19, user).

For every cube of a split (latent meta order): M members rolled out from the 5 context steps (fixed unpacking,
scripts/gen/eval_v2_gen.members), as EO-VAE frame tokens of the 20 target frames. Written as fp16 memmaps under
gen/forecast/: <split>_w.npy (N, M, 20, 256, 128) with the forcing, <split>_nw.npy (N, M_nw, 20, 256, 128) with the
forcing switched off (if --members_nw > 0), <split>_names.json (cube paths relative to the dataset root, without
the split prefix: <season>/<cube>.nc, as the baseline loader sees them). Seeded per split: reproducible.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.greenearthnet import WORK, GenLatents  # noqa: E402
from scripts.gen.eval_v2_gen import load_model, members  # noqa: E402
from train_utils import to_device  # noqa: E402

OUT = WORK / "forecast"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="/nfs-stor/diaa.abuhani/eojepa/runs/v2_gen")
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--members", type=int, default=4)
    ap.add_argument("--members_nw", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    dev = torch.device("cuda")
    pred, stats, cfg, step = load_model(Path(a.run), dev)
    tvf = cfg["loss"]["token_valid_frac"]
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"v2 predictor step {step}", flush=True)
    for split in a.splits:
        ds = GenLatents(split, stats, weather=cfg["data"].get("weather", "weather"))
        N = len(ds)
        names = [n[len(split) + 1:] if n.startswith(split + "/") else n for n in ds.meta["name"]]
        (OUT / f"{split}_names.json").write_text(json.dumps(names))
        outs = {"w": (a.members, {})}
        if a.members_nw:
            outs["nw"] = (a.members_nw, {"use_cond": False})
        mm = {k: np.lib.format.open_memmap(OUT / f"{split}_{k}.npy", mode="w+", dtype=np.float16,
                                           shape=(N, m, 20, 256, 128)) for k, (m, _) in outs.items()}
        dl = DataLoader(ds, batch_size=a.batch_size, num_workers=a.workers)
        gen = torch.Generator(device=dev).manual_seed(0)
        t0 = time.time()
        for k_, b in enumerate(dl):
            b = to_device(b, dev)
            idx = b["idx"].cpu().numpy()
            for k, (m, kw) in outs.items():
                f, _ = members(pred, b, m, tvf, gen, **kw)                       # (m, B, 20, 256, 128)
                mm[k][idx] = f.permute(1, 0, 2, 3, 4).half().cpu().numpy()
            if k_ % 100 == 0:
                print(f"{split} {k_ * a.batch_size}/{N} {(time.time() - t0) / 60:.1f} min", flush=True)
        for v in mm.values():
            v.flush()
        print(f"{split} done: {N} cubes, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
