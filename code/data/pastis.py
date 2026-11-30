"""PASTIS (Garnot & Landrieu 2021) early-season windows, laid out like an EarthNet2021 sample.

PASTIS: 2433 patches over four S2 tiles in France, 128 x 128 at 10 m, 33-61 irregular acquisitions from
Sep 2018 to Nov 2019, 10 bands (B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12; DN = reflectance x 1e4), no cloud
masks, semantic labels (0 background, 1-18 crops, 19 void), 5 geographic folds.

A window of 150 days from `start` becomes 15 steps of 10 days = 30 frame slots, as in EN21. Step k takes
the acquisitions in days [10k, 10k + 10): the two clearest (chronological), or the one available repeated
twice; a step without any acquisition repeats the nearest one and is marked invalid (-> [CLD] tokens in the
predictor, masked in the probe). Cloud rule (no mask is shipped): blue (B2) reflectance > 0.15, or a zero
pixel. Slot dates are nominal (day 5j + 4, as in EN21). Pixels stay at 10 m: an EN21 cube is 128 px at 20 m,
so PASTIS patches cover a quarter of the area at twice the resolution (one token = 80 m instead of 160 m).

Sample: video (30, 4, 128, 128) R,G,B,NIR standardised with the EN21 band stats, valid (30, 128, 128), dem
(1, 128, 128) standardised with the EN21 DEM stats, doy (30,), latlon (2,), year (), meso (the ERA5-only
action field, or zeros when the model runs unconditioned), label (128, 128) uint8, fold, idx.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .earthnet2021 import meso_tensor

PASTIS = Path("/nfs-stor/diaa.abuhani/geojepa/data/PASTIS")
STATIC = Path("/nfs-stor/diaa.abuhani/eojepa/pastis/static.npz")
RGBN = [2, 1, 0, 6]            # B4, B3, B2, B8 in the PASTIS band order
BLUE, CLOUD_BLUE = 0, 0.15
VOID, N_CLASSES = 19, 20
N_STEPS, DAYS_PER_STEP = 15, 10


def _dates(props) -> list[dt.date]:
    d = props["dates-S2"]
    d = json.loads(d.replace("'", '"')) if isinstance(d, str) else d
    return [dt.datetime.strptime(str(d[k]), "%Y%m%d").date() for k in sorted(d, key=int)]


def select_frames(dates: list[dt.date], start: dt.date, clear: np.ndarray) -> tuple[list[int], list[bool]]:
    """30 acquisition indices (2 per step) and whether each step had any acquisition in its 10 days."""
    idx, ok = [], []
    days = np.array([(d - start).days for d in dates])
    for k in range(N_STEPS):
        a, b = k * DAYS_PER_STEP, (k + 1) * DAYS_PER_STEP
        cand = np.nonzero((days >= a) & (days < b))[0]
        if len(cand):
            best = sorted(cand[np.argsort(-clear[cand], kind="stable")[:2]].tolist())
            idx += best if len(best) == 2 else best * 2
            ok.append(True)
        else:
            j = int(np.argmin(np.abs(days - (a + b) / 2)))
            idx += [j, j]
            ok.append(False)
    return idx, ok


class PastisWindows(Dataset):
    def __init__(self, start: str, stats_path: str, meso_shape: tuple | None = None, era: str | None = None,
                 tessera: str | None = None):
        """meso_shape (days, vars, 40, 40): zeros for an unconditioned model. era: era5land/full folder -> the
        window's ERA5-only drivers (pastis_<start>.npy, built by scripts/build_pastis.py --era)."""
        self.start = dt.date.fromisoformat(start)
        meta = json.loads((PASTIS / "metadata.geojson").read_text())["features"]
        self.ids = [int(f["properties"]["ID_PATCH"]) for f in meta]
        self.folds = np.array([int(f["properties"]["Fold"]) for f in meta])
        self.dates = [_dates(f["properties"]) for f in meta]
        st = np.load(STATIC)
        assert st["ids"].tolist() == self.ids, "static.npz is out of sync with metadata.geojson"
        self.latlon, self.dem = st["latlon"], st["dem"]
        s = np.load(stats_path)
        self.band_mean = s["band_mean"][None, :, None, None]
        self.band_std = s["band_std"][None, :, None, None]
        self.dem_mean, self.dem_std = float(s["dem_mean"]), float(s["dem_std"])
        self.meso_shape, self.era = meso_shape, None
        if era:
            names = np.load(f"{era}/pastis_{start}_names.npy").tolist()
            assert names == self.ids
            self.era = np.load(f"{era}/pastis_{start}.npy", mmap_mode="r")
            es = np.load(f"{era}/stats.npz")
            self.era_mean, self.era_std = es["mean"][None, :, None, None], es["std"][None, :, None, None]
        self.tes = None
        if tessera:                            # previous-year Tessera per patch (scripts/extract_tessera_pastis.py)
            t = np.load(tessera)
            assert t["ids"].tolist() == self.ids
            self.tes = {"emb": t["emb"], "valid": t["valid"]}
        slot = [self.start + dt.timedelta(days=5 * j + 4) for j in range(2 * N_STEPS)]
        self.doy = torch.tensor([d.timetuple().tm_yday for d in slot], dtype=torch.float32)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        pid = self.ids[i]
        x = np.load(PASTIS / "DATA_S2" / f"S2_{pid}.npy", mmap_mode="r")
        blue = x[:, BLUE].astype(np.float32) / 1e4                                   # (T, H, W)
        clear_px = (blue <= CLOUD_BLUE) & (x[:, RGBN].astype(np.int32).sum(1) > 0)
        idx, ok = select_frames(self.dates[i], self.start, clear_px.mean((1, 2)))
        v = x[idx][:, RGBN].astype(np.float32) / 1e4                                 # (30, 4, H, W) reflectance
        valid = clear_px[idx] & np.repeat(np.array(ok), 2)[:, None, None]
        video = np.nan_to_num((v - self.band_mean) / self.band_std)
        dem = ((self.dem[i] - self.dem_mean) / self.dem_std)[None].astype(np.float32)
        if self.era is not None:
            meso = meso_tensor(None, self.era[i], None, None, self.era_mean, self.era_std, era_only=True)
        else:
            meso = torch.zeros(self.meso_shape, dtype=torch.float16)
        label = np.load(PASTIS / "ANNOTATIONS" / f"TARGET_{pid}.npy")[0].astype(np.uint8)
        extra = {}
        if self.tes is not None:
            extra = {"tessera": torch.from_numpy(self.tes["emb"][i].astype(np.float32).reshape(-1, 128)),
                     "tessera_valid": torch.from_numpy(self.tes["valid"][i].astype(np.float32).reshape(-1))}
        return {
            **extra,
            "video": torch.from_numpy(video),
            "valid": torch.from_numpy(np.ascontiguousarray(valid)),
            "dem": torch.from_numpy(dem),
            "doy": self.doy,
            "latlon": torch.from_numpy(self.latlon[i]),
            "year": torch.tensor(float(self.start.year)),
            "meso": meso,
            "label": torch.from_numpy(label),
            "fold": torch.tensor(self.folds[i]),
            "idx": torch.tensor(i),
        }
