"""GreenEarthNet (Benson et al., 2024; EarthNet2021x minicubes, CC-BY-NC-SA) for the v2 forcing world model.

Raw cubes (NetCDF4 read with h5py, CF packing undone): 150 daily time steps, Sentinel-2 every 5 days (s2_avail),
128 x 128 px at 20 m. A cube = 30 frames (5-daily): 10 context + 20 target, as in EarthNet2021 (frame_day 5i + 4).
Pixel validity = the official evaluation mask: s2_dlmask < 1 (learned cloud mask: 0 free sky) and SCL in
{1, 2, 4, 5, 6, 7} (eval.py of the GreenEarthNet repo), and all bands finite.
Steps of the world model: 15 steps of 2 frames (10 days); step k = frames 2k, 2k + 1.

Training never reads the pixels: it uses EO-VAE latents written once by scripts/gen/encode_gen_latents.py
(<root>/latents/<split>.npy (N, 30, 256, 128) fp16, <split>_valid.npy (N, 30, 256) uint8 clear-pixel percentage per
token, <split>_meta.json) and per-cube daily ERA5 (scripts/gen/build_gen_weather.py: <root>/weather/<split>.npy
(N, 240, 18) float32 = 90 antecedent days + the cube's 150 days).
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

sys.path.insert(0, "/nfs-stor/diaa.abuhani/eojepa/pylib")
import h5py  # noqa: E402

GEN_ROOT = Path("/nfs-stor/diaa.abuhani/eojepa/data/greenearthnet")
WORK = Path("/nfs-stor/diaa.abuhani/eojepa/gen")                 # latents, weather, stats for the v2 model
BANDS = ["s2_B04", "s2_B03", "s2_B02", "s2_B8A"]                # R, G, B, NIR (EO-VAE order; WL 0.665/0.56/0.49/0.865)
EOBS = ["eobs_tg", "eobs_tn", "eobs_tx", "eobs_rr", "eobs_pp", "eobs_hu", "eobs_fg", "eobs_qq"]
N_FRAMES, N_CTX_FRAMES, N_STEPS, N_CTX_STEPS, DAYS_PER_STEP, HIST = 30, 10, 15, 5, 10, 90
DAY0 = dt.date(1950, 1, 1)
SCL_OK = (1, 2, 4, 5, 6, 7)


def list_split(split: str, root: Path = GEN_ROOT) -> list[str]:
    return sorted(str(p) for p in (root / split).rglob("*.nc"))


def _var(h, k):
    """CF-decoded float32 array (packing scale/offset applied, fill -> NaN)."""
    d = h[k]
    x = d[()].astype(np.float32)
    fv = d.attrs.get("_FillValue")
    if fv is not None:
        x[d[()] == np.asarray(fv).item()] = np.nan
    sf, off = d.attrs.get("scale_factor"), d.attrs.get("add_offset")
    if sf is not None:
        x = x * np.float32(np.asarray(sf).item())
    if off is not None:
        x = x + np.float32(np.asarray(off).item())
    return x


def read_cube(path: str, pixels: bool = True) -> dict:
    """frames (30, 4, 128, 128) reflectance R,G,B,NIR (NaN where missing); valid (30, 128, 128) bool;
    lc (128, 128) ESA WorldCover class; dem; lat, lon (cube centre); start (first day); frame_days (30,);
    eobs (150, 8) daily E-OBS (cube-averaged, physical units)."""
    with h5py.File(path) as h:
        t = h["time"][()]
        # units are "days since 1950-01-01" in the test splits but "days since <cube-specific date>" in train
        units = h["time"].attrs.get("units", b"days since 1950-01-01")
        units = units.decode() if isinstance(units, bytes) else str(units)
        assert units.startswith("days since "), units
        start = dt.date.fromisoformat(units[11:21]) + dt.timedelta(days=int(t[0]))
        lat, lon = h["lat"][()], h["lon"][()]
        avail = np.nan_to_num(_var(h, "s2_avail")) > 0
        idx = np.flatnonzero(avail)
        if len(idx) != N_FRAMES:                                     # fall back to the 5-daily grid
            idx = np.arange(4, 150, 5)
        out = {"start": start, "frame_days": idx, "lat": float(lat.mean()), "lon": float(lon.mean()),
               "eobs": np.stack([_var(h, k) for k in EOBS], 1)}
        if pixels:
            fr = np.stack([_var(h, k)[idx] for k in BANDS], 1)                         # (30, 4, H, W)
            dl = _var(h, "s2_dlmask")[idx]
            scl = _var(h, "s2_SCL")[idx]
            out["frames"] = fr
            # official GreenEarthNet evaluation mask (eval.py compute_metrics): dlmask < 1 and SCL in {1,2,4,5,6,7}
            out["valid"] = (dl < 1) & np.isin(np.nan_to_num(scl, nan=0), SCL_OK) & np.isfinite(fr).all(1)
            out["lc"] = np.nan_to_num(_var(h, "esawc_lc")).astype(np.int16)
            out["dem"] = _var(h, "cop_dem")
    return out


# ------------------------------------------------------------------------------------------------ forcing
# ERA5 daily fields (scripts/gen/download_era5_daily.py), same 18 as the global benchmark (Open-Meteo ERA5)
FIELDS = ["t2m_mean", "t2m_max", "t2m_min", "d2m_mean", "rh_mean", "tcc_mean", "tp_sum", "sf_sum", "wind_mean",
          "wind_max", "sp_mean", "ssrd_sum", "swvl1", "swvl2", "swvl3", "stl1", "stl2", "stl3"]
SUMS = [FIELDS.index(k) for k in ("tp_sum", "sf_sum", "ssrd_sum")]
N_STATS = 18 * 5 + 3                                                 # mean, median, min, max, std + 3 sums = 93


def window_stats(d: np.ndarray, sums=SUMS) -> np.ndarray:
    """Daily fields (n_days, F) -> 5 F + len(sums) statistics: mean, median, min, max, population std of each field,
    then the window sums of the accumulated fields (ERA5: precipitation, snowfall, radiation = the global
    benchmark's 93). NaN days are ignored."""
    with np.errstate(all="ignore"):
        s = [np.nanmean(d, 0), np.nanmedian(d, 0), np.nanmin(d, 0), np.nanmax(d, 0), np.nanstd(d, 0)]
        return np.concatenate(s + [np.nansum(d[:, sums], 0)]).astype(np.float32)


def step_forcing(daily: np.ndarray, n_steps: int = N_STEPS, first: int = 10, dps: int = DAYS_PER_STEP,
                 hist: int = HIST, sums=SUMS) -> np.ndarray:
    """Per-step forcing features (n_steps, 2 * 93 + 1). daily (hist + 150, 18). The action of step k describes the
    transition k -> k + 1 (V-JEPA 2-AC): statistics over cube days [first + k dps, first + (k + 1) dps), plus the
    same statistics over the 90 days before that window (antecedent memory: soil water, heat), plus the window
    length in days (so monthly steps of the global benchmark use the same definition)."""
    out = []
    for k in range(n_steps):
        a = hist + first + k * dps
        b = min(a + dps, daily.shape[0])
        cur = daily[a:b] if b > a else daily[-1:]
        out.append(np.concatenate([window_stats(cur, sums), window_stats(daily[max(0, a - hist):a], sums), [b - a]]))
    return np.stack(out).astype(np.float32)


# ------------------------------------------------------------------------------------------------ dataset
class GenLatents(Dataset):
    """Training / evaluation view on the precomputed latents: one cube per item.
    Returns vae (30, 256, 128) fp16 EO-VAE tokens per frame, tok_valid (30, 256) clear fraction, forcing (15, 187)
    standardised, date (15, 4) (sin/cos day of year of the step's second frame, year offset, step length / 10), idx."""

    def __init__(self, split: str, stats: dict | None = None, work: Path = WORK, indices=None, weather: str = "weather"):
        self.lat = np.load(work / "latents" / f"{split}.npy", mmap_mode="r")
        self.tv = np.load(work / "latents" / f"{split}_valid.npy", mmap_mode="r")
        self.meta = json.loads((work / "latents" / f"{split}_meta.json").read_text())
        # forcing source: gen/weather (ERA5 0.25 deg, (N, 15, 187)) or gen/weather_era5land (ERA5-Land, (N, 15, 167))
        self.forcing = np.load(work / weather / f"{split}_forcing.npy", mmap_mode="r")
        self.stats = stats
        self.idx = np.arange(len(self.meta["name"])) if indices is None else np.asarray(indices)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i])
        f = np.nan_to_num(np.asarray(self.forcing[j], dtype=np.float32))
        if self.stats is not None:
            f = (f - self.stats["mean"]) / self.stats["std"]
        start = dt.date.fromisoformat(self.meta["start"][j])
        days = np.asarray(self.meta["frame_days"][j])[1::2]                                 # second frame of each step
        doy = np.array([(start + dt.timedelta(days=int(d))).timetuple().tm_yday for d in days], np.float32)
        ang = 2 * np.pi * doy / 365.25
        year = np.full_like(doy, (start.year - 2019) / 2.0)
        date = np.stack([np.sin(ang), np.cos(ang), year, np.ones_like(doy)], 1)
        return {"vae": torch.from_numpy(np.asarray(self.lat[j])), "tok_valid": torch.from_numpy(np.asarray(self.tv[j]) / 100.0).float(),
                "forcing": torch.from_numpy(f), "date": torch.from_numpy(date), "idx": j}
