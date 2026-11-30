"""GreenEarthNet-v1 evaluation: the fine-tuned v1 hybrid (configs/gv1_hybrid.yaml) on the GreenEarthNet test tracks.

For every cube: the decoded EO-VAE forecast (frozen fine-tuned EO-VAE decoder, as eval_hybrid.py) of the joint model
and of each conditioning switched off (eval_hybrid compose methods: forecast / no_tessera = weather only /
no_weather = Tessera only / nocond), as NDVI per cube: <out>/<method>/<track>/<meta name>.npz with ndvi_mean (20, 128, 128) fp16 (main env has no
xarray), converted to official NetCDF by scripts/gen/to_netcdf.py (baseline env), then scored by score_gen.py and the
response suite (--nc_dir). Resumable: cubes already written are skipped.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import eval_hybrid as EH  # noqa: E402
from data.gen_v1 import GenV1  # noqa: E402
from models.world_model import WorldModel  # noqa: E402
from train_utils import to_device  # noqa: E402

METHODS = ["forecast", "no_tessera", "no_weather", "nocond"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/nfs-stor/diaa.abuhani/eojepa/runs/gv1_hybrid/best.pt")
    ap.add_argument("--vae_ckpt", default="/nfs-stor/diaa.abuhani/eojepa/runs/eovae_ft/best.pt")
    ap.add_argument("--out", default="/nfs-stor/diaa.abuhani/eojepa/preds/gv1_hybrid")
    ap.add_argument("--tracks", nargs="+", default=["val_chopped", "ood-t_chopped", "ood-s_chopped", "ood-st_chopped"])
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save_rgbn", action="store_true", help="also keep the joint forecast's reflectance (UniTS metrics)")
    a = ap.parse_args()
    dev = torch.device("cuda")
    wm = WorldModel.load(a.ckpt, dev)
    dec = EH.Decoder(a.vae_ckpt, dev)
    st = np.load(wm.cfg["data"]["stats"])
    bstats = tuple(torch.tensor(st[k], device=dev).view(1, 1, -1, 1, 1) for k in ("band_mean", "band_std"))
    EH.MODE["name"] = "compose"
    meths = {k: v for k, v in EH.methods(wm.pred).items() if k in METHODS}
    print(f"{a.ckpt}: step {wm.step}, methods {list(meths)}", flush=True)
    out = Path(a.out)
    for track in a.tracks:
        ds = GenV1(track, tessera=bool(wm.cfg["data"].get("tessera")), limit=a.limit)
        names = ds.meta["name"]
        dl = DataLoader(ds, batch_size=a.batch_size, num_workers=a.workers)
        for k, b in enumerate(dl):
            idx = b["idx"].tolist()
            if all((out / "forecast" / track / names[i]).with_suffix(".npz").exists() for i in idx):
                continue
            b = to_device(b, dev)
            preds = EH.predict(wm, dec, b, bstats, meths)               # (B, 20, 4, H, W) R, G, B, NIR
            for m, x in preds.items():
                if m not in METHODS:
                    continue
                x = x.float()
                ndvi = ((x[:, :, 3] - x[:, :, 0]) / (x[:, :, 3] + x[:, :, 0] + 1e-8)).clamp(-1, 1).cpu().half().numpy()
                rgbn = x.clamp(0, 1).cpu().half().numpy() if (a.save_rgbn and m == "forecast") else None
                for j, i in enumerate(idx):
                    dst = (out / m / track / names[i]).with_suffix(".npz")
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if rgbn is not None:                                # (20, 4, H, W) R, G, B, NIR for UniTS metrics
                        np.savez_compressed(dst, ndvi_mean=ndvi[j], rgbn=rgbn[j])
                    else:
                        np.savez_compressed(dst, ndvi_mean=ndvi[j])
            if k % 100 == 0:
                print(f"{track} {k * a.batch_size}/{len(ds)}", flush=True)
        print(f"{track} done", flush=True)


if __name__ == "__main__":
    main()
