"""EO-WM benchmarks (github.com/Luo-Z13/EO-WM) for the frozen world model + pixel read-outs.

--bench seasonal : Seasonal Matched-Pair (422 pairs, 818 unique windows). Windows follow the reference
                   script: frames [70 * year_index + window_start_frame_in_year, +30) of the concatenated
                   seasonal cube (70 context + 140 target frames).
--bench extreme  : Extreme Summer (1440 windows): frames in_indices + out_indices of the concatenated extreme
                   cube (20 context + 40 target frames); all are contiguous 30-frame slices.
In both, the first 10 frames are context and the last 20 the forecast.
Each window gets its own dates (cube start + 5 days per frame) and its own E-OBS weather features
(clim / anom / stress, computed exactly as for training cubes from that window's 150 days).
Methods: probe, decoder (pixel read-outs of the stage-2 forecast), oracle (decoder on the true future's
latents), persistence (last cloud-free context pixel). Metrics are the verbatim EO-WM code:
eval/eowm_seasonal_metrics.py (per-window NDVI / pixel MAE, DRR, DHR, PDC) and eval/eowm_extreme_metrics.py
(NDVI / pixel MAE, trough NDVI MAE, drop-amplitude error, by drop-amplitude tertile). One deterministic
forecast per window.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from data.cubes import cube_latlon, frame_doy, parse_name
from data.earthnet2021 import BAND_ORDER, anchor_item, meso_tensor
from data.weather import cube_features, to_physical
from eval.eowm_ens import WindowENS
from eval.eowm_extreme_metrics import ExtremeMetricAccumulator, parse_benchmark_meta
from eval.eowm_seasonal_metrics import PairMetricComputer, compute_window_summary
from eval.windows import CSV as CSVS, load_windows, window_path
from models.world_model import WorldModel
from train_decoder import build_heads, read_out, to_reflectance, world_model_ckpt
from train_utils import to_device
from paths import remap

METHODS = ("probe", "decoder", "oracle", "persistence")


class SeasonalWindows(Dataset):
    def __init__(self, wins, stats_path, meso: bool = False, era5land: str | None = None, bench: str = "",
                 tessera: str | None = None, vae_latents: str | None = None, anchors: str | None = None):
        self.w, self.meso = wins, meso
        self.anc = None
        if anchors:                            # prior-year anchors per window uid (pair_anchors.py --bench)
            z = np.load(f"{anchors}/{bench}_windows.npz")
            idx = {n: i for i, n in enumerate(z["names"])}
            self.a_idx = [idx[w["uid"]] for w in wins]
            self.anc = {k: z[k] for k in ("row", "frame", "ok")}
            self.vae_pool = np.load(f"{vae_latents}/train.npy", mmap_mode="r")
        self.vae = None
        if vae_latents:                        # precomputed EO-VAE tokens per window (scripts/encode_vae_latents.py)
            idx = {n: i for i, n in enumerate(np.load(f"{vae_latents}/{bench}_windows_names.npy"))}
            self.v_idx = [idx[w["uid"]] for w in wins]
            self.vae = np.load(f"{vae_latents}/{bench}_windows.npy", mmap_mode="r")
        self.tes = None
        if tessera:                            # previous-year Tessera per window, keyed by window uid
            z = np.load(tessera)
            idx = {n: i for i, n in enumerate(z["names"])}
            self.t_idx = [idx[w["uid"]] for w in wins]
            self.tes = {"emb": z["emb"], "valid": z["valid"]}
        s = np.load(stats_path)
        self.band_mean = s["band_mean"][None, :, None, None]
        self.band_std = s["band_std"][None, :, None, None]
        self.dem_mean, self.dem_std = float(s["dem_mean"]), float(s["dem_std"])
        self.clim = {k: s[k] for k in ("tiles", "mean", "std", "g_mean", "g_std", "var_mean", "var_std")}
        self.var_mean, self.var_std = s["var_mean"][None, :, None, None], s["var_std"][None, :, None, None]
        self.era = None
        if era5land:
            idx = {n: i for i, n in enumerate(np.load(f"{era5land}/{bench}_windows_names.npy"))}
            self.e_idx = [idx[w["uid"]] for w in wins]
            self.era = np.load(f"{era5land}/{bench}_windows.npy", mmap_mode="r")
            es = np.load(f"{era5land}/stats.npz")
            self.era_mean, self.era_std = es["mean"][None, :, None, None], es["std"][None, :, None, None]
            self.era_only = Path(era5land).name == "full"

    def __len__(self):
        return len(self.w)

    def __getitem__(self, i):
        w = self.w[i]
        return self.build(i, np.load(w["ctx"]), np.load(w["tgt"]))

    def build(self, i, zc, zt, phys_all=None):
        """Sample for window i from already-opened context/target files (zc, zt: npz or dict). phys_all: the
        cube's whole daily mesoscale field in physical units, when several windows of one cube are built."""
        w = self.w[i]
        s = w["start"]
        hrd = np.concatenate([zc["highresdynamic"], zt["highresdynamic"]], -1)[..., s:s + 30]   # (H, W, 5, 30)
        fake = window_path(w)                        # carries the window's start date
        start = parse_name(fake)["start"]

        valid = ~((hrd[:, :, 4, :] >= 0.5) | np.isnan(hrd[:, :, :4, :]).any(2))
        video = hrd[:, :, BAND_ORDER, :].astype(np.float32).transpose(3, 2, 0, 1)
        video = np.nan_to_num((video - self.band_mean) / self.band_std)
        dem = zc["highresstatic"][..., 0].astype(np.float32) * 4000 - 2000
        dem = np.nan_to_num((dem - self.dem_mean) / self.dem_std)[None]
        phys = (to_physical(zc["mesodynamic"]) if phys_all is None else phys_all)[5 * s:5 * s + 150]  # (150, 5, 80, 80)
        assert phys.shape[0] == 150, (w["uid"], phys.shape)
        wf = cube_features(fake, phys, self.clim)
        lat, lon = cube_latlon(fake)
        # reference GT convention: nan -> 0, clip [0, 1], EN21 band order; valid = quality mask == 0
        gt = np.clip(np.nan_to_num(hrd[:, :, :4, 10:].astype(np.float32)), 0, 1).transpose(2, 3, 0, 1)  # (C, T, H, W)
        gt_valid = (1.0 - np.nan_to_num(hrd[:, :, 4, 10:].astype(np.float32))).transpose(2, 0, 1)[None]
        extra = {}
        if self.vae is not None:
            extra["vae"] = torch.from_numpy(np.ascontiguousarray(self.vae[self.v_idx[i]]))
        if self.tes is not None:
            j = self.t_idx[i]
            extra["tessera"] = torch.from_numpy(self.tes["emb"][j].astype(np.float32).reshape(-1, self.tes["emb"].shape[-1]))
            extra["tessera_valid"] = torch.from_numpy(self.tes["valid"][j].astype(np.float32).reshape(-1))
        if self.anc is not None:
            extra["anchor"], extra["anchor_ok"] = anchor_item(self.anc, self.a_idx[i], self.vae_pool)
        if self.meso:
            era = self.era[self.e_idx[i]] if self.era is not None else None
            extra["meso"] = meso_tensor(phys, era, self.var_mean, self.var_std,
                                        *((self.era_mean, self.era_std) if era is not None else (None, None)),
                                        era_only=era is not None and self.era_only)
        return {
            **extra,
            "video": torch.from_numpy(video),
            "valid": torch.from_numpy(np.ascontiguousarray(valid.transpose(2, 0, 1))),
            "dem": torch.from_numpy(dem),
            "clim": torch.from_numpy(wf["clim"]), "anom": torch.from_numpy(wf["anom"]),
            "stress": torch.from_numpy(wf["stress"]),
            "doy": torch.from_numpy(frame_doy(fake)),
            "latlon": torch.tensor([np.nan_to_num(lat), np.nan_to_num(lon)], dtype=torch.float32),
            "year": torch.tensor(float(start.year)),
            "gt": torch.from_numpy(np.ascontiguousarray(gt)), "gt_valid": torch.from_numpy(np.ascontiguousarray(gt_valid)),
            "idx": torch.tensor(i),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decoder_ckpt", default="/nfs-stor/diaa.abuhani/eojepa/runs/decoder/best.pt")
    ap.add_argument("--bench", choices=["seasonal", "extreme"], default="seasonal")
    ap.add_argument("--out", default="/nfs-stor/diaa.abuhani/eojepa/eval")
    ap.add_argument("--name", default="", help="subdirectory for this read-out (default: decoder run dir name)")
    ap.add_argument("--limit", type=int, default=0, help="debug: first n windows (pair metrics then cover fewer pairs)")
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
    st = np.load(cfg["data"]["stats"])
    bstats = tuple(torch.tensor(st[k], device=dev).view(1, 1, -1, 1, 1) for k in ("band_mean", "band_std"))
    name = a.name or Path(cfg["run"]["dir"]).name
    out = Path(a.out, name, {"seasonal": "seasonal_pairs", "extreme": "extreme_summer"}[a.bench])
    out.mkdir(parents=True, exist_ok=True)

    wins = load_windows(a.bench)[: a.limit or None]
    flags = wm.data_flags()
    ds = SeasonalWindows(wins, cfg["data"]["stats"], flags["meso"], flags["era5land"], a.bench,
                         wm.tessera_path(f"{a.bench}_windows"))
    dl = DataLoader(ds, batch_size=a.batch_size, num_workers=a.workers)
    print(f"{a.bench}: {len(wins)} windows; {wm.kind} step {wm.step}, read-out {name} step {s['step']} "
          f"(residual={residual})", flush=True)

    summaries = {m: {} for m in METHODS}
    acc = {m: ExtremeMetricAccumulator() for m in METHODS}
    ens = {m: WindowENS() for m in METHODS}          # EarthNetScore as in the EO-WM reference evaluation
    with torch.no_grad():
        for b in dl:
            b = to_device(b, dev)
            p, y = wm.forecast_and_truth(b)
            res = read_out(heads, p, y, b, residual)
            for m, x in res.items():
                x = to_reflectance(x.float(), *bstats)[:, :, BAND_ORDER].permute(0, 2, 1, 3, 4).cpu()  # (B, C, T, H, W)
                for j, i in enumerate(b["idx"].tolist()):
                    ens[m].update(x[j], b["gt"][j].cpu(), b["gt_valid"][j].cpu())
                    if a.bench == "seasonal":
                        summ, _ = compute_window_summary(x[j:j + 1], b["gt"][j].cpu(), b["gt_valid"][j].cpu(),
                                                         wins[i]["uid"])
                        summaries[m][wins[i]["uid"]] = summ
                    else:
                        acc[m].update_sample(x[j:j + 1], b["gt"][j].cpu(), b["gt_valid"][j].cpu(),
                                             parse_benchmark_meta(wins[i]["meta"]))

    if a.bench == "extreme":
        res = {m: acc[m].compute_summary() for m in METHODS}
        for m in METHODS:
            e = ens[m].compute()
            res[m].update({"ENS": e["EarthNetScore"], **{f"ENS_{k}": v for k, v in e.items() if k != "EarthNetScore"}})
        for m in METHODS:
            json.dump({"overall": res[m], "per_sample": acc[m].get_per_sample_records()}, open(out / f"{m}.json", "w"),
                      default=float)
        keys = ("ENS", "ndvi_mae", "pixel_mae", "trough_ndvi_mae", "drop_amplitude_error")
        print(f"\n{'method':<12}" + "".join(f"{k:>22}" for k in keys))
        for m, r in res.items():
            print(f"{m:<12}" + "".join(f"{r.get(k, float('nan')):>22.4f}" for k in keys))
        print("\nby drop-amplitude tertile: trough NDVI MAE / drop-amplitude error")
        for m, r in res.items():
            print(f"{m:<12}" + "".join(f"  {b}: {v.get('trough_ndvi_mae', float('nan')):.4f} / "
                                       f"{v.get('drop_amplitude_error', float('nan')):.4f} (n={v['n_samples']})"
                                       for b, v in r["by_extreme_bin"].items()))
        return

    rows = {}
    for m in METHODS:
        overall, per_pair = PairMetricComputer(CSVS["seasonal"], summaries[m]).compute_all()
        e = ens[m].compute()
        overall.update({"ENS": e["EarthNetScore"], **{f"ENS_{k}": v for k, v in e.items() if k != "EarthNetScore"}})
        rows[m] = overall
        json.dump({"overall": overall, "per_pair": per_pair}, open(out / f"{m}.json", "w"), default=float)
    keys = ("ENS", "per_window_ndvi_mae", "per_window_pixel_mae", "DRR_mean", "DHR", "PDC_spearman", "n_pairs_evaluated")
    print(f"\n{'method':<12}" + "".join(f"{k:>22}" for k in keys))
    for m, r in rows.items():
        print(f"{m:<12}" + "".join(f"{r.get(k, float('nan')):>22.4f}" for k in keys))


if __name__ == "__main__":
    main()
