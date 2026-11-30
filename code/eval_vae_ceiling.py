"""Reconstruction ceiling of EO-VAE (github.com/nilsleh/eo-vae, Apache-2.0; weights nilsleh/eo-vae) as a target
latent: encode the TRUE future frames, decode them with the frozen VAE decoder, and score the result exactly like a
forecast read-out (EO-WM Seasonal / Extreme metrics, EarthNet2021 test predictions for ENS). No training.

EO-VAE is a Flux-style KL autoencoder with wavelength-conditioned dynamic input/output convolutions, trained on
TerraMesh S2L2A (12 bands), S2L1C, S2RGB and S1RTC. Our 4 bands (B04, B03, B02, B08) go in with their own
wavelengths, a band subset it never saw in training, which is what this test measures. Input scaling follows its
S2L2A "custom" normalisation: DN = reflectance x 1e4 + 1000 (pre-2022 baseline harmonisation), clip [0, 1e4],
z-score with its per-band stats. Variants:
  vae_up      128 px (20 m) -> bilinear 256 px (the 10 m training GSD) -> latent 32 x 32 x 32 (packed: 16 x 16 x 128,
              exactly our token grid) -> decode 256 -> area-downsample 128
  vae_native  128 px as is -> latent 16 x 16 x 32 (packed 8 x 8 x 128) -> decode 128
Methods written: vae_up, vae_native, persistence (last cloud-free context pixel).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, "/nfs-stor/diaa.abuhani/eojepa/pylib_eovae")            # einops, lightning, omegaconf
sys.path.insert(0, "/nfs-stor/diaa.abuhani/eojepa/eo-vae")                 # eo_vae package (commit 8e65a27)
from eo_vae.models.new_autoencoder import EOFluxVAE  # noqa: E402

from data.cubes import cube_name, list_cubes  # noqa: E402
from data.earthnet2021 import BAND_ORDER, EarthNet2021Test  # noqa: E402
from eval.eowm_extreme_metrics import ExtremeMetricAccumulator, parse_benchmark_meta  # noqa: E402
from eval.eowm_seasonal_metrics import PairMetricComputer, compute_window_summary  # noqa: E402
from eval.windows import CSV as CSVS, load_windows  # noqa: E402
from eval_eowm import SeasonalWindows  # noqa: E402
from train_decoder import persistence  # noqa: E402
from train_utils import to_device  # noqa: E402

VAE_DIR = "/nfs-stor/diaa.abuhani/eojepa/weights/eo-vae"
STATS = "/nfs-stor/diaa.abuhani/eojepa/stats/stats.npz"
WVS_RGBN = [0.665, 0.56, 0.49, 0.842]
L2A_MEAN = {0.665: 2175.4543, 0.56: 2043.5834, 0.49: 1825.5669, 0.842: 3417.3660}   # EO-VAE S2L2A custom stats
L2A_STD = {0.665: 2125.3351, 0.56: 2044.6618, 0.49: 2140.1035, 0.842: 1839.0210}
METHODS = ("vae_up", "vae_native", "persistence")


class VAE:
    def __init__(self, dev, nir_wl: float = 0.842, offset: float = 1000, split_nir: bool = False):
        """nir_wl: wavelength given for NIR (B08 0.842 or B8A 0.865); offset: DN offset added to reflectance x 1e4;
        split_nir: encode RGB and NIR in two separate calls (each a band set closer to its training modalities)."""
        self.m = EOFluxVAE.from_config(f"{VAE_DIR}/model_config.yaml", f"{VAE_DIR}/eo-vae.ckpt", device=dev)
        self.dev, self.off, self.split = dev, offset, split_nir
        self.wl = [0.665, 0.56, 0.49, nir_wl]

    def _enc_dec(self, x, wl, up):
        w = torch.tensor(wl, device=self.dev)
        mu = torch.tensor([L2A_MEAN.get(v, L2A_MEAN[0.842]) for v in wl], device=self.dev).view(1, -1, 1, 1)
        sd = torch.tensor([L2A_STD.get(v, L2A_STD[0.842]) for v in wl], device=self.dev).view(1, -1, 1, 1)
        x = ((x * 1e4 + self.off).clamp(0, 1e4) - mu) / sd
        if up:
            x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
        y = self.m.decode(self.m.encode_to_latent(x, w), w)
        if up:
            y = F.interpolate(y, size=(128, 128), mode="area")
        return ((y * sd + mu - self.off) / 1e4).clamp(0, 1)

    @torch.no_grad()
    def recon(self, refl: torch.Tensor, up: bool, chunk: int = 40) -> torch.Tensor:
        """refl (N, 4, 128, 128) reflectance R,G,B,NIR -> reconstruction, same shape."""
        outs = []
        for x in refl.split(chunk):
            if self.split:
                outs.append(torch.cat([self._enc_dec(x[:, :3], self.wl[:3], up), self._enc_dec(x[:, 3:], self.wl[3:], up)], 1))
            else:
                outs.append(self._enc_dec(x, self.wl, up))
        return torch.cat(outs)


def predictions(vae, b, bstats):
    """Reflectance forecasts (B, 20, 4, H, W) in R,G,B,NIR for every method."""
    refl = (b["video"] * bstats[1] + bstats[0]).clamp(0, 1)
    fut = refl[:, 10:]
    B = fut.size(0)
    out = {m: vae.recon(fut.flatten(0, 1), up=m == "vae_up").view_as(fut) for m in ("vae_up", "vae_native")}
    out["persistence"] = (persistence(b["video"], b["valid"]) * bstats[1] + bstats[0]).clamp(0, 1)
    return out


def bench(vae, name, which, dev, bstats, workers, limit):
    out = Path("/nfs-stor/diaa.abuhani/eojepa/eval", name, {"seasonal": "seasonal_pairs", "extreme": "extreme_summer"}[which])
    out.mkdir(parents=True, exist_ok=True)
    wins = load_windows(which)[: limit or None]
    dl = DataLoader(SeasonalWindows(wins, STATS), batch_size=4, num_workers=workers)
    summ = {m: {} for m in METHODS}
    acc = {m: ExtremeMetricAccumulator() for m in METHODS}
    for b in dl:
        b = to_device(b, dev)
        for m, x in predictions(vae, b, bstats).items():
            x = x.float()[:, :, BAND_ORDER].permute(0, 2, 1, 3, 4).cpu()
            for j, i in enumerate(b["idx"].tolist()):
                if which == "seasonal":
                    summ[m][wins[i]["uid"]], _ = compute_window_summary(x[j:j + 1], b["gt"][j].cpu(),
                                                                          b["gt_valid"][j].cpu(), wins[i]["uid"])
                else:
                    acc[m].update_sample(x[j:j + 1], b["gt"][j].cpu(), b["gt_valid"][j].cpu(),
                                         parse_benchmark_meta(wins[i]["meta"]))
    for m in METHODS:
        if which == "extreme":
            r = acc[m].compute_summary()
            json.dump({"overall": r, "per_sample": acc[m].get_per_sample_records()}, open(out / f"{m}.json", "w"),
                      default=float)
            keys = ("ndvi_mae", "pixel_mae", "trough_ndvi_mae", "drop_amplitude_error")
        else:
            r, per_pair = PairMetricComputer(CSVS["seasonal"], summ[m]).compute_all()
            json.dump({"overall": r, "per_pair": per_pair}, open(out / f"{m}.json", "w"), default=float)
            keys = ("per_window_ndvi_mae", "per_window_pixel_mae", "DRR_mean", "DHR", "PDC_spearman")
        print(f"{which} {m:<12}" + "".join(f"  {k} {r.get(k, float('nan')):.4f}" for k in keys), flush=True)


def en21(vae, name, split, dev, bstats, workers, limit):
    paths = list_cubes(split, "/nfs-stor/diaa.abuhani/eojepa/data/earthnet2021")[: limit or None]
    ds = EarthNet2021Test(paths, STATS, f"/nfs-stor/diaa.abuhani/eojepa/stats/weather_{split}.npz", None, False, None,
                          split)
    dl = DataLoader(ds, batch_size=4, num_workers=workers)
    root = Path("/nfs-stor/diaa.abuhani/eojepa/preds", name, split)
    for k, b in enumerate(dl):
        b = to_device(b, dev)
        for m, x in predictions(vae, b, bstats).items():
            x = x.float()[:, :, BAND_ORDER].permute(0, 3, 4, 2, 1).cpu().numpy().astype(np.float16)
            for j, i in enumerate(b["idx"].tolist()):
                f = root / m / Path(paths[i]).parent.name / cube_name(paths[i])
                f.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(f, highresdynamic=x[j])
        if k % 100 == 0:
            print(f"{split} {k * 4}/{len(ds)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="readout_vae_ceiling")
    ap.add_argument("--benches", nargs="*", default=["extreme", "seasonal"])
    ap.add_argument("--splits", nargs="*", default=["iid_test_split", "ood_test_split"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--setup", default="", help="'auto': the best input setup of scripts/vae_band_diag.py")
    a = ap.parse_args()
    dev = torch.device("cuda")
    kw = {}
    if a.setup == "auto":
        d = json.load(open("/nfs-stor/diaa.abuhani/eojepa/eval/vae_band_diag.json"))
        b = d["setups"][d["best"]]
        kw = {"nir_wl": b["nir_wl"], "offset": b["offset"], "split_nir": b["mode"] == "split"}
        print(f"input setup {d['best']}: {kw}", flush=True)
    vae = VAE(dev, **kw)
    st = np.load(STATS)
    bstats = tuple(torch.tensor(st[k], device=dev).view(1, 1, -1, 1, 1) for k in ("band_mean", "band_std"))
    for w in a.benches:
        bench(vae, a.name, w, dev, bstats, a.workers, a.limit)
    for s in a.splits:
        en21(vae, a.name, s, dev, bstats, a.workers, a.limit)
    print("done", flush=True)


if __name__ == "__main__":
    main()
