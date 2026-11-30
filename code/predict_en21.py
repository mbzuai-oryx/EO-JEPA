"""Write EarthNet2021 test-split predictions for official ENS scoring.

For every context cube of the split, writes <out>/<method>/<tile>/<cube>.npz with key "highresdynamic",
shape (128, 128, 4, 20) float16 reflectance in EN21 band order (B, G, R, NIR), which is what the
EarthNet toolkit's EarthNetScore reads. Methods:
  probe, decoder  read-outs of the frozen world model's forecast (train_decoder.py heads; stage 2 or AC,
                  residual or not, as the decoder checkpoint says)
  oracle          decoder on the encoder tokens of the TRUE future frames (ceiling, not a forecast)
  persistence     last cloud-free context pixel (no model)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.cubes import cube_name, list_cubes
from data.earthnet2021 import BAND_ORDER, EarthNet2021Test
from models.world_model import WorldModel
from train_decoder import build_heads, read_out, to_reflectance, world_model_ckpt
from train_utils import to_device
from paths import remap

METHODS = ("probe", "decoder", "oracle", "persistence")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decoder_ckpt", default="/nfs-stor/diaa.abuhani/eojepa/runs/decoder/best.pt")
    ap.add_argument("--split", default="iid_test_split")
    ap.add_argument("--out", default="/nfs-stor/diaa.abuhani/eojepa/preds")
    ap.add_argument("--name", default="", help="subdirectory for this read-out (default: decoder run dir name)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    dev = torch.device("cuda")

    s = torch.load(remap(a.decoder_ckpt), map_location="cpu")
    cfg = s["cfg"] = remap(s["cfg"])
    wm = WorldModel.load(world_model_ckpt(cfg), dev)
    residual = cfg["model"].get("residual", False)
    heads = build_heads(wm.dim, cfg["model"]["decoder"])
    heads.load_state_dict(s["heads"]); heads.to(dev).eval()

    d = cfg["data"]
    flags = wm.data_flags()
    paths = list_cubes(a.split, d["root"])[: a.limit or None]
    ds = EarthNet2021Test(paths, d["stats"], str(Path(d["stats"]).parent / f"weather_{a.split}.npz"),
                          wm.tessera_path(a.split), flags["meso"], flags["era5land"], a.split)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.workers)
    st = np.load(d["stats"])
    bstats = tuple(torch.tensor(st[k], device=dev).view(1, 1, -1, 1, 1) for k in ("band_mean", "band_std"))
    out = Path(a.out) / (a.name or Path(cfg["run"]["dir"]).name) / a.split
    print(f"{a.split}: {len(ds)} cubes, {wm.kind} step {wm.step}, read-out step {s['step']} "
          f"(residual={residual}) -> {out}", flush=True)

    n = 0
    with torch.no_grad():
        for b in dl:
            b = to_device(b, dev)
            p, y = wm.forecast_and_truth(b)
            res = read_out(heads, p, y, b, residual)
            for k, x in res.items():
                x = to_reflectance(x.float(), *bstats)[:, :, BAND_ORDER]          # R,G,B,NIR -> B,G,R,NIR
                x = x.permute(0, 3, 4, 2, 1).cpu().numpy().astype(np.float16)    # (B, H, W, C, T)
                for j, i in enumerate(b["idx"].tolist()):
                    f = out / k / Path(paths[i]).parent.name / cube_name(paths[i])
                    f.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(f, highresdynamic=x[j])
            n += p.size(0)
            if n % 400 < a.batch_size:
                print(f"{n}/{len(ds)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
