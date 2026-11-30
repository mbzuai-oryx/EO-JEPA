"""Per-band EO-VAE reconstruction diagnostic on clear EarthNet2021 pixels (why NDVI error is high when pixel MAE is
low). For a few input set-ups, reports per-band bias and MAE (reflectance) and NDVI MAE / bias on vegetated pixels
(true NDVI >= 0.3), over the cloud-free pixels of frames from held-out training cubes."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_vae_ceiling import VAE  # noqa: E402
from data.cubes import train_val_split  # noqa: E402
from data.earthnet2021 import BAND_ORDER, invalid_mask  # noqa: E402

OUT = "/nfs-stor/diaa.abuhani/eojepa/eval/vae_band_diag.json"
SETUPS = [  # name, nir wavelength, DN offset, upsample, bands fed
    ("up_off1000", 0.842, 1000, True, "rgbn"),
    ("up_off0", 0.842, 0, True, "rgbn"),
    ("up_nir865", 0.865, 1000, True, "rgbn"),
    ("native_off1000", 0.842, 1000, False, "rgbn"),
    # ("up_split", ...): a 1-band NIR call crashes in EO-VAE's dynamic conv (bias shape bug), so not tested
]


def run(vae, refl, nir_wl, off, up, mode):
    vae.off, vae.split, vae.wl = off, mode == "split", [0.665, 0.56, 0.49, nir_wl]
    with torch.no_grad():
        return vae.recon(refl, up)


def main():
    dev = torch.device("cuda")
    vae = VAE(dev)
    st = np.load("/nfs-stor/diaa.abuhani/eojepa/stats/stats.npz")
    _, val = train_val_split("/nfs-stor/diaa.abuhani/eojepa/data/earthnet2021", 0.02)
    frames, masks = [], []
    for p in val[:60]:
        h = np.load(p)["highresdynamic"]
        ok = ~invalid_mask(h)                                            # (H, W, T)
        good = np.nonzero(ok.mean((0, 1)) > 0.8)[0][:4]
        for t in good:
            frames.append(np.nan_to_num(h[:, :, BAND_ORDER, t]).transpose(2, 0, 1))
            masks.append(ok[:, :, t])
    refl = torch.tensor(np.stack(frames), dtype=torch.float32, device=dev).clamp(0, 1)
    m = torch.tensor(np.stack(masks), device=dev)
    print(f"{len(frames)} clear frames from {min(60, len(val))} validation cubes", flush=True)
    ndvi = lambda x: (x[:, 3] - x[:, 0]) / (x[:, 3] + x[:, 0]).clamp(min=1e-4)
    nt = ndvi(refl)
    veg = m & (nt >= 0.3)
    res = {}
    for name, nir, off, up, mode in SETUPS:
        rec = torch.cat([run(vae, x, nir, off, up, mode) for x in refl.split(32)])
        d = (rec - refl)
        bias = [float(d[:, c][m].mean()) for c in range(4)]
        mae = [float(d[:, c][m].abs().mean()) for c in range(4)]
        nd = ndvi(rec) - nt
        print(f"{name:<16} bias R,G,B,NIR {np.round(bias, 4)}  MAE {np.round(mae, 4)}  "
              f"NDVI MAE {float(nd[veg].abs().mean()):.4f} bias {float(nd[veg].mean()):+.4f}", flush=True)
        res[name] = {"nir_wl": nir, "offset": off, "up": up, "mode": mode, "ndvi_mae": float(nd[veg].abs().mean()),
                     "pixel_mae": float(np.mean(mae))}
    best = min(res, key=lambda k: res[k]["ndvi_mae"])
    json.dump({"setups": res, "best": best}, open(OUT, "w"), indent=1)
    print(f"best setup by NDVI MAE: {best} -> {OUT}", flush=True)
    print(f"true mean refl R,G,B,NIR {[round(float(refl[:, c][m].mean()), 4) for c in range(4)]}", flush=True)


if __name__ == "__main__":
    main()
