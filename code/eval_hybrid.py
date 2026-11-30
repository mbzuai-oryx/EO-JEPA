"""Evaluate the hybrid world model (configs/stage2_ac_hybrid.yaml): EO-VAE token forecasts decoded to pixels by the
fine-tuned EO-VAE decoder (no trained read-out), on the EO-WM Seasonal / Extreme benchmarks and the EarthNet2021
test splits (predictions for ENS), with every conditioning input switched off one at a time.

Methods:
  forecast      full model (ERA5 action, Tessera land context, DEM, date)
  no_weather    weather action -> null token        no_tessera  Tessera prefix -> null tokens
  no_dem        DEM embedding off                   no_date     date (state) token -> null
  nocond        weather and Tessera both off
  vae_oracle    EO-VAE reconstruction of the TRUE future frames (ceiling of this target)
  latent_persistence  encoders + decoder, no predictor: per token, the last clear context EO-VAE token, held for
                the whole horizon and decoded (--mode encoders; isolates what the predictor adds)
  persistence   last cloud-free context pixel
Outputs: eval/<name>/{seasonal_pairs,extreme_summer}/<method>.json and preds/<name>/<split>/<method>/...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.cubes import cube_name, list_cubes
from data.earthnet2021 import BAND_ORDER, EarthNet2021Test
from eval.eowm_ens import WindowENS
from eval.eowm_extreme_metrics import ExtremeMetricAccumulator, parse_benchmark_meta
from eval.eowm_seasonal_metrics import PairMetricComputer, compute_window_summary
from eval.windows import CSV as CSVS, load_windows
from eval_eowm import SeasonalWindows
from models.world_model import N_CTX_STEPS, N_STEPS, WorldModel
from train_decoder import persistence
from train_eovae import VAE_DIR, WL, EOFluxVAE, from_vae
from train_stage2_ac import ablations, vae_targets
from train_utils import to_device

ROOT = Path("/nfs-stor/diaa.abuhani/eojepa")


class Decoder:
    """Frozen fine-tuned EO-VAE decoder: packed tokens (N, 256, 128) -> reflectance (N, 4, 128, 128) R,G,B,NIR."""

    def __init__(self, ckpt, dev):
        self.m = EOFluxVAE.from_config(f"{VAE_DIR}/model_config.yaml", f"{VAE_DIR}/eo-vae.ckpt", device=dev)
        if ckpt != "base":                      # "base": released weights (smoke tests only)
            self.m.load_state_dict(torch.load(ckpt, map_location="cpu")["vae"])
        self.m.eval()
        self.wvs = torch.tensor(WL, device=dev)

    @torch.no_grad()
    def __call__(self, tok, chunk=40):
        out = []
        for t in tok.split(chunk):
            z = t.float().transpose(1, 2).reshape(t.size(0), -1, 16, 16)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = self.m.decode(z, self.wvs)
            out.append(from_vae(y).clamp(0, 1))
        return torch.cat(out)


MODE = {"name": "ablation"}
SHIFTS = (-10, -5, 0, 5, 10)                   # days: weather-timing ensemble members
WEATHER_OFF = {"use_cond": False, "use_tessera": True}   # guidance baseline: weather off, land context kept


def methods(pred):
    """ablation: the full model and every input switched off. tradeoff: weather guidance w (forecast = no-weather +
    w * (weather - no-weather), w = 1 is the full model) and weather-timing ensembles (median of the decoded forecasts
    with the ERA5 sequence shifted by SHIFTS days), for the accuracy / drop-size trade-off."""
    if MODE["name"] == "flow":                 # probabilistic head: one pool of 8 sampled futures per window, scored
        # as the median of its first k samples for every k in POOL_K (fm_median1 is a single sample), so the
        # accuracy-vs-number-of-samples curve costs no more than the 8-sample median alone
        return {"forecast": {}, "fm_pool": {"sample": True, "n": max(POOL_K), "pool": POOL_K}}
    if MODE["name"] == "tradeoff":
        m = {f"cfg_{w:.2f}": {"cfg_scale": w, "uncond": WEATHER_OFF} for w in (0.0, 0.25, 0.5, 0.75)}
        m["forecast"] = {}
        m["ens_shift"] = {"shifts": SHIFTS}
        m["ens_shift_cfg_0.50"] = {"shifts": SHIFTS, "cfg_scale": 0.5, "uncond": WEATHER_OFF}
        return m
    if MODE["name"] == "modes":                # operating modes: forecast (Tessera on) vs response (Tessera off), and
        # the Tessera guidance dial between them: no_tessera + b (forecast - no_tessera), b = 1 forecast, b = 0 response
        m = {"forecast": {}, "response": {"use_cond": True, "use_tessera": False}}
        m.update({f"tes_{b:.2f}": {"cfg_scale": b, "uncond": {"use_cond": True, "use_tessera": False}}
                  for b in (0.25, 0.5, 0.75)})
        return m
    if MODE["name"] == "anchor":               # prior-year anchor model: anchor on vs switched off (same weights)
        return {"forecast": {}, "no_anchor": {"use_anchor": False}}
    if MODE["name"] == "encoders":             # predictor vs encoders alone: forecast, latent_persistence, vae_oracle
        return {"forecast": {}}
    if MODE["name"] == "compose":              # scripts/compose_search.py: forecast = nocond + a (weather-only - nocond)
        return {"forecast": {}, "nocond": {"use_cond": False},          # + b (tessera-only - nocond), per task
                "no_tessera": {"use_cond": True, "use_tessera": False}, "no_weather": {"use_cond": False, "use_tessera": True}}
    m = {"forecast": {}, "nocond": {"use_cond": False}}
    m.update(ablations(pred))
    return m


ONLY: set = set()                              # --only: restrict the evaluated outputs (method or fm_median<k> names)
POOL_K = (1, 2, 3, 4, 8)


def out_names(name, kw):
    return [f"fm_median{k}" for k in kw["pool"]] if "pool" in kw else [name]


def sel_methods(pred):
    m = methods(pred)
    return {k: v for k, v in m.items() if not ONLY or any(o in ONLY for o in out_names(k, v))}


def method_names(pred):
    names = [o for k, v in methods(pred).items() for o in out_names(k, v)]
    return [o for o in names if not ONLY or o in ONLY]


def shift_meso(m, s: int):
    """Shift the daily meteorology (B, T, V, H, W) by s days (s > 0: weather arrives later), edges repeated."""
    if s > 0:
        return torch.cat([m[:, :1].expand(-1, s, -1, -1, -1), m[:, :-s]], 1)
    if s < 0:
        return torch.cat([m[:, -s:], m[:, -1:].expand(-1, -s, -1, -1, -1)], 1)
    return m


EXTRA = {"ablation": ["vae_oracle"], "encoders": ["latent_persistence", "vae_oracle"]}


def latent_persistence(zvt, fv):
    """zvt (B, 15, 256, 2, C) EO-VAE tokens, fv (B, 15, 256, 2) clear-frame weights -> (B * 20, 256, C): per token,
    the last clear context frame (the last context frame where no frame is clear), repeated for the 20 target frames."""
    B, C = zvt.size(0), zvt.size(-1)
    z = zvt[:, :N_CTX_STEPS].permute(0, 1, 3, 2, 4).reshape(B, 2 * N_CTX_STEPS, 256, C)
    v = fv[:, :N_CTX_STEPS].permute(0, 1, 3, 2).reshape(B, 2 * N_CTX_STEPS, 256) > 0
    t = torch.arange(2 * N_CTX_STEPS, device=z.device).view(1, -1, 1)
    last = torch.where(v, t, torch.full_like(t, -1)).amax(1)                    # (B, 256)
    last = torch.where(last < 0, torch.full_like(last, 2 * N_CTX_STEPS - 1), last)
    held = z.gather(1, last[:, None, :, None].expand(-1, 1, -1, C)).squeeze(1)  # (B, 256, C)
    return held[:, None].expand(-1, 20, -1, -1).reshape(-1, 256, C)


@torch.no_grad()
def predict(wm, dec, b, bstats, meths):
    """Reflectance (B, 20, 4, H, W) R,G,B,NIR per method."""
    z, tv = wm._steps(b)
    zin, zvt, fv = vae_targets(b, wm.tvf)
    B = z.size(0)
    out = {}
    meso = b.get("meso")
    for name, kw in meths.items():
        kw = dict(kw)
        members = []
        n, pool = kw.pop("n", 1), kw.pop("pool", None)
        for s in [x for x in kw.pop("shifts", (0,)) for _ in range(n)]:
            bb = {**b, "meso": shift_meso(meso, s)} if s else b
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, vc = wm.pred.rollout(bb, z[:, :N_CTX_STEPS], tv[:, :N_CTX_STEPS], N_STEPS - N_CTX_STEPS,
                                        zv_ctx=zin[:, :N_CTX_STEPS], **kw)
            C = vc.size(-1) // 2
            tok = vc.float().view(B, -1, 256, 2, C).permute(0, 1, 3, 2, 4).reshape(-1, 256, C)
            members.append(dec(tok).view(B, 20, 4, 128, 128))
        if pool:
            for k in pool:
                out[f"fm_median{k}"] = members[0] if k == 1 else torch.stack(members[:k]).median(0).values
        else:
            out[name] = members[0] if len(members) == 1 else torch.stack(members).median(0).values
    if "vae_oracle" in EXTRA.get(MODE["name"], []):
        true = zvt[:, N_CTX_STEPS:].permute(0, 1, 3, 2, 4).reshape(-1, 256, zvt.size(-1))
        out["vae_oracle"] = dec(true).view(B, 20, 4, 128, 128)
    if "latent_persistence" in EXTRA.get(MODE["name"], []):
        out["latent_persistence"] = dec(latent_persistence(zvt, fv)).view(B, 20, 4, 128, 128)
    out["persistence"] = (persistence(b["video"], b["valid"]) * bstats[1] + bstats[0]).clamp(0, 1)
    return out


@torch.no_grad()
def validate(wm, dec, name, vae_dir, bstats, dev, workers, limit):
    """Reflectance MAE and NDVI MAE (vegetated: true NDVI >= 0.2) on cloud-free future pixels of the 2% held-out
    training cubes, per method."""
    from data.earthnet2021 import EarthNet2021
    from data.cubes import train_val_split
    d, flags = wm.cfg["data"], wm.data_flags()
    _, val = train_val_split(d["root"], d.get("val_frac", 0.02))
    ds = EarthNet2021(val[: limit or None], d["stats"], d["weather"], flags["tessera"], flags["meso"], flags["era5land"],
                      vae_latents=vae_dir)
    dl = DataLoader(ds, batch_size=4, num_workers=workers)
    nd = lambda x: (x[:, :, 3] - x[:, :, 0]) / (x[:, :, 3] + x[:, :, 0]).clamp(min=1e-3)
    acc = {}
    for b in dl:
        b = to_device(b, dev)
        tgt = (b["video"][:, 10:] * bstats[1] + bstats[0]).clamp(0, 1)
        m = b["valid"][:, 10:]
        veg = m & (nd(tgt) >= 0.2)
        for k, x in predict(wm, dec, b, bstats, sel_methods(wm.pred)).items():
            if ONLY and k not in ONLY and k != "persistence":
                continue
            a = acc.setdefault(k, [0.0, 0, 0.0, 0])
            a[0] += float((x - tgt).abs().mean(2)[m].sum()); a[1] += int(m.sum())
            a[2] += float((nd(x) - nd(tgt)).abs()[veg].sum()); a[3] += int(veg.sum())
    res = {k: {"refl_mae": a[0] / max(a[1], 1), "ndvi_mae": a[2] / max(a[3], 1)} for k, a in acc.items()}
    out = ROOT / "eval" / name / "val_heldout.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    for k, r in res.items():
        print(f"val {k:<20} refl MAE {r['refl_mae']:.4f}  NDVI MAE {r['ndvi_mae']:.4f}", flush=True)


def bench(wm, dec, which, name, vae_dir, bstats, dev, workers, limit):
    out_dir = ROOT / "eval" / name / {"seasonal": "seasonal_pairs", "extreme": "extreme_summer"}[which]
    out_dir.mkdir(parents=True, exist_ok=True)
    wins = load_windows(which)[: limit or None]
    flags = wm.data_flags()
    ds = SeasonalWindows(wins, wm.cfg["data"]["stats"], flags["meso"], flags["era5land"], which,
                         wm.tessera_path(f"{which}_windows"), vae_latents=vae_dir,
                         anchors=wm.cfg["data"].get("anchors") if getattr(wm.pred, "anchor", "") else None)
    dl = DataLoader(ds, batch_size=4, num_workers=workers)
    meths = method_names(wm.pred) + EXTRA.get(MODE["name"], []) + ["persistence"]
    if ONLY:
        meths = [m for m in meths if m in ONLY]
    summ = {m: {} for m in meths}
    acc = {m: ExtremeMetricAccumulator() for m in meths}
    ens = {m: WindowENS() for m in meths}
    save = MODE["name"] == "compose"
    sdir, mm = out_dir.parent / "compose" / which, {}
    if save:
        sdir.mkdir(parents=True, exist_ok=True)
        json.dump([w["uid"] for w in wins], open(sdir / "uids.json", "w"))

    def keep(key, idx, arr):
        if key not in mm:
            dt = np.float32 if key.startswith("gt") else np.float16           # targets exact, forecasts fp16
            mm[key] = np.lib.format.open_memmap(sdir / f"{key}.npy", mode="w+", dtype=dt,
                                                shape=(len(wins), *arr.shape[1:]))
        mm[key][idx] = arr.numpy().astype(mm[key].dtype)

    for b in dl:
        b = to_device(b, dev)
        if save:
            idx = b["idx"].cpu().numpy()
            keep("gt", idx, b["gt"].float().cpu()); keep("gt_valid", idx, b["gt_valid"].float().cpu())
        for m, x in predict(wm, dec, b, bstats, sel_methods(wm.pred)).items():
            if m not in meths:
                continue
            x = x.float()[:, :, BAND_ORDER].permute(0, 2, 1, 3, 4).cpu()
            if save:
                keep(m, b["idx"].cpu().numpy(), x)
            for j, i in enumerate(b["idx"].tolist()):
                ens[m].update(x[j], b["gt"][j].cpu(), b["gt_valid"][j].cpu())
                if which == "seasonal":
                    summ[m][wins[i]["uid"]], _ = compute_window_summary(x[j:j + 1], b["gt"][j].cpu(),
                                                                          b["gt_valid"][j].cpu(), wins[i]["uid"])
                else:
                    acc[m].update_sample(x[j:j + 1], b["gt"][j].cpu(), b["gt_valid"][j].cpu(),
                                         parse_benchmark_meta(wins[i]["meta"]))
    for v in mm.values():
        v.flush()
    for m in meths:
        e = ens[m].compute()
        if which == "extreme":
            r = acc[m].compute_summary()
            r.update({"ENS": e["EarthNetScore"], **{f"ENS_{k}": v for k, v in e.items() if k != "EarthNetScore"}})
            json.dump({"overall": r, "per_sample": acc[m].get_per_sample_records()}, open(out_dir / f"{m}.json", "w"),
                      default=float)
            keys = ("ENS", "ndvi_mae", "pixel_mae", "trough_ndvi_mae", "drop_amplitude_error")
        else:
            r, per_pair = PairMetricComputer(CSVS["seasonal"], summ[m]).compute_all()
            r.update({"ENS": e["EarthNetScore"], **{f"ENS_{k}": v for k, v in e.items() if k != "EarthNetScore"}})
            json.dump({"overall": r, "per_pair": per_pair}, open(out_dir / f"{m}.json", "w"), default=float)
            keys = ("ENS", "per_window_ndvi_mae", "per_window_pixel_mae", "DRR_mean", "DHR", "PDC_spearman")
        print(f"{which} {m:<12}" + "".join(f"  {k} {r.get(k, float('nan')):.4f}" for k in keys), flush=True)


def en21(wm, dec, split, name, vae_dir, bstats, dev, workers, limit):
    d = wm.cfg["data"]
    flags = wm.data_flags()
    paths = list_cubes(split, d["root"])[: limit or None]
    ds = EarthNet2021Test(paths, d["stats"], str(Path(d["stats"]).parent / f"weather_{split}.npz"),
                          wm.tessera_path(split), flags["meso"], flags["era5land"], split, vae_latents=vae_dir,
                          anchors=d.get("anchors") if getattr(wm.pred, "anchor", "") else None)
    dl = DataLoader(ds, batch_size=4, num_workers=workers)
    root = ROOT / "preds" / name / split
    for k, b in enumerate(dl):
        b = to_device(b, dev)
        for m, x in predict(wm, dec, b, bstats, sel_methods(wm.pred)).items():
            if ONLY and m not in ONLY:
                continue
            x = x.float()[:, :, BAND_ORDER].permute(0, 3, 4, 2, 1).cpu().numpy().astype(np.float16)
            for j, i in enumerate(b["idx"].tolist()):
                f = root / m / Path(paths[i]).parent.name / cube_name(paths[i])
                f.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(f, highresdynamic=x[j])
        if k % 100 == 0:
            print(f"{split} {k * 4}/{len(ds)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "runs/stage2_ac_hybrid/best.pt"))
    ap.add_argument("--vae_ckpt", default=str(ROOT / "runs/eovae_ft/best.pt"))
    ap.add_argument("--name", default="readout_hybrid")
    ap.add_argument("--benches", nargs="*", default=["extreme", "seasonal"])
    ap.add_argument("--splits", nargs="*", default=["iid_test_split", "ood_test_split"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--mode", default="ablation", choices=["ablation", "tradeoff", "flow", "compose", "modes", "encoders", "anchor"])
    ap.add_argument("--only", nargs="*", default=[], help="evaluate only these methods (e.g. forecast cfg_0.50 "
                    "persistence vae_oracle)")
    ap.add_argument("--val", action="store_true", help="also score every method on the held-out training cubes "
                    "(reflectance / NDVI MAE): where an operating point is chosen, without touching the benchmarks")
    a = ap.parse_args()
    dev = torch.device("cuda")
    wm = WorldModel.load(a.ckpt, dev)
    dec = Decoder(a.vae_ckpt, dev)
    vae_dir = wm.cfg["data"]["vae_latents"]
    st = np.load(wm.cfg["data"]["stats"])
    bstats = tuple(torch.tensor(st[k], device=dev).view(1, 1, -1, 1, 1) for k in ("band_mean", "band_std"))
    MODE["name"] = a.mode
    ONLY.update(a.only)
    print(f"{a.name}: {wm.kind} step {wm.step}, mode {a.mode}, methods {list(methods(wm.pred))}", flush=True)
    if a.val:
        validate(wm, dec, a.name, vae_dir, bstats, dev, a.workers, a.limit)
    for w in a.benches:
        bench(wm, dec, w, a.name, vae_dir, bstats, dev, a.workers, a.limit)
    for s in a.splits:
        en21(wm, dec, s, a.name, vae_dir, bstats, dev, a.workers, a.limit)
    print("done", flush=True)


if __name__ == "__main__":
    main()
