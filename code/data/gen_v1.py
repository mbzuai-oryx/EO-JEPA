"""GreenEarthNet cubes in the v1 hybrid's sample format (GreenEarthNet-v1, 2026-10-21).

Same dict as data/earthnet2021.EarthNet2021 for what the meteo_tessera hybrid reads:
  video (30, 4, 128, 128) R, G, B, NIR (B8A) reflectance, standardised with the EarthNet2021 band statistics
  valid (30, 128, 128)    official GreenEarthNet mask (dlmask < 1, SCL in {1,2,4,5,6,7}, finite)
  dem (1, 128, 128)       Copernicus DEM, standardised with the EarthNet2021 DEM statistics
  doy (30,), year ()      day of year of every frame, start year (date token)
  latlon (2,)             cube centre (unused: use_location false)
  meso (240, 15, 40, 40)  ERA5-Land daily field (gen_v1/era5land, EarthNet2021 ERA5-Land statistics)
  tessera (256, 128), tessera_valid (256,)   previous-year Tessera v1 (gen_v1/tessera)
  vae (30, 256, 128)      fine-tuned EO-VAE tokens (gen/latents, the same encoder as v1)
  idx                     position in the split (prediction file names)
Cube order = gen/latents/<split>_meta.json.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from data.earthnet2021 import meso_tensor
from data.greenearthnet import GEN_ROOT, WORK, read_cube

GV1 = Path("/nfs-stor/diaa.abuhani/eojepa/gen_v1")
EN21_STATS = "/nfs-stor/diaa.abuhani/eojepa/stats/stats.npz"


class GenV1(Dataset):
    def __init__(self, split: str, stats_path: str = EN21_STATS, tessera: bool = True, limit: int = 0):
        self.split = split
        self.meta = json.loads((WORK / "latents" / f"{split}_meta.json").read_text())
        n = len(self.meta["name"])
        self.idx = np.arange(n)[: limit or None]
        s = np.load(stats_path)
        self.band_mean = s["band_mean"][None, :, None, None]
        self.band_std = s["band_std"][None, :, None, None]
        self.dem_mean, self.dem_std = float(s["dem_mean"]), float(s["dem_std"])
        self.vae = np.load(WORK / "latents" / f"{split}.npy", mmap_mode="r")
        self.era = np.load(GV1 / "era5land" / f"{split}.npy", mmap_mode="r")
        names = list(np.load(GV1 / "era5land" / f"{split}_names.npy"))
        assert names == self.meta["name"], f"{split}: ERA5-Land cube order differs from the latents"
        st = np.load(GV1 / "era5land" / "stats.npz")
        self.era_mean, self.era_std = st["mean"][None, :, None, None], st["std"][None, :, None, None]
        self.tes = None
        if tessera:
            z = np.load(GV1 / "tessera" / f"tessera_{split}_y-1.npz")
            assert list(z["names"]) == self.meta["name"], f"{split}: Tessera cube order differs from the latents"
            self.tes = {"emb": z["emb"], "valid": z["valid"]}

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = int(self.idx[k])
        c = read_cube(str(GEN_ROOT / self.meta["name"][i]))
        video = np.nan_to_num((c["frames"].astype(np.float32) - self.band_mean) / self.band_std)
        dem = np.nan_to_num((np.asarray(c["dem"], np.float32) - self.dem_mean) / self.dem_std)[None]
        start = c["start"]
        doy = np.array([(start + dt.timedelta(days=int(d))).timetuple().tm_yday for d in c["frame_days"]], np.float32)
        out = {
            "video": torch.from_numpy(video),
            "valid": torch.from_numpy(np.ascontiguousarray(c["valid"])),
            "dem": torch.from_numpy(dem),
            "doy": torch.from_numpy(doy),
            "year": torch.tensor(float(start.year)),
            "latlon": torch.tensor([c["lat"], c["lon"]], dtype=torch.float32),
            "meso": meso_tensor(None, self.era[i], None, None, self.era_mean, self.era_std, era_only=True),
            "vae": torch.from_numpy(np.ascontiguousarray(self.vae[i])),
            "idx": torch.tensor(i),
        }
        if self.tes is not None:
            out["tessera"] = torch.from_numpy(self.tes["emb"][i].astype(np.float32).reshape(-1, self.tes["emb"].shape[-1]))
            out["tessera_valid"] = torch.from_numpy(self.tes["valid"][i].astype(np.float32).reshape(-1))
        return out
